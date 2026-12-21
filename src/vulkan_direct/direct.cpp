// First standalone Forge decoder. No graph runtime or external model library.
// Input is a bounded index into a single local Qwen3-8B Q6_K checkpoint.
#include "vk_device.hpp"
#include "shaders.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using U = uint32_t;
using Clock = chrono::steady_clock;
static constexpr bool dynamicStep(U v) { return v==44 || v==45 || v==47 || v>=49; }
constexpr U H=4096, F=12288, KV=1024, L=36, V=151936, chunk=32768;
constexpr uint64_t MiB=1ull<<20;
static void require(bool ok, const char* why) {
    if (!ok) throw invalid_argument(why);
}
static double elapsed(Clock::time_point start) {
    return chrono::duration<double,milli>(Clock::now()-start).count();
}
static uint64_t number(uint64_t lo, uint64_t hi) {
    uint64_t n=0;
    require(bool(cin>>n) && n>=lo && n<=hi,"wire_integer");
    return n;
}
static string escaped(string s) {
    for(auto& c:s) if (c=='"'||c=='\\'||c<32||c>126) c='_';
    return "\""+s+"\"";
}
static vector<U> ids(U count) {
    vector<U> result(count);
    for(auto& id:result) id=U(number(0,V-1));
    return result;
}
struct Request {
    string file;
    U device,reserve,ctx,n,steps;
    bool bench,profile,resident;
    vector<U> variants,tokens,stop;
    vector<uint64_t> offsets;
    Request() {
        string version;
        getline(cin,version);
        resident=version=="FVR1";
        require(resident || version=="FVD1","wire_version");
        getline(cin,file);
        require(!file.empty() && file.size()<32768,"wire_path");
        device=U(number(0,255)); reserve=U(number(0,1048576));
        ctx=U(number(128,4096)); n=U(number(1,ctx-1)); steps=U(number(1,256));
        bench=number(0,1)!=0; profile=number(0,1)!=0;
        require(!(resident && bench),"resident_bench");
        require(n+steps<=ctx && (!bench || (n==192 && steps==64)),"wire_length");
        U nv=U(number(1,bench?12:1));
        for(U i=0;i<nv;i++) {
            U v=U(number(0,92));
            // Bench runs include a four-step crossing ending at position
            // 257. Normal requests never pay for this extra correctness probe.
            require(!bench || !dynamicStep(v) || ctx>=258,"replay_context");
            require(find(variants.begin(),variants.end(),v)==variants.end(),"wire_variants");
            variants.push_back(v);
        }
        tokens=ids(n+(bench?steps:0));
        stop=ids(U(number(1,16)));
        for(U i=0;i<3+11*L;i++) offsets.push_back(number(32,1ull<<38));
        string eof;
        if(resident) {
            require(bool(getline(cin,eof)) && eof.find_first_not_of(" \t\r")==string::npos,"wire_trailing");
        } else require(!(cin>>eof),"wire_trailing");
    }
    // Later lines carry only count, generation limit and the new input IDs.
    // They cannot change model, context, device, variant or stop conditions.
    bool next() {
        char line[32768];
        if(!cin.getline(line,sizeof(line))) {
            require(cin.eof() && !cin.gcount(),"resident_frame");
            return false;
        }
        require(strlen(line)+1==size_t(cin.gcount()),"resident_frame");
        istringstream frame(line);
        require(bool(frame>>n>>steps) && n>0 && n<ctx && steps>0 && steps<=256 &&
                n+steps<=ctx,"wire_length");
        tokens.resize(n);
        for(U& id:tokens) require(bool(frame>>id) && id<V,"wire_token");
        string trailing;
        require(!(frame>>trailing),"wire_trailing");
        return true;
    }
};

struct Layer {
    int q,k,v,o,qn,kn,an,fn,gate,up,down,kc,vc;
};
struct Decoder {
    const Request& r;
    Device d;
    uint64_t allocated=0, budget=0;
    int dot,quick=-1,wide=-1,matrix=-1,tile,embedding,rms,rope,attention,swiglu;
    int vector64=-1, panel96=-1, compact=-1;
    int reorder=-1, planes16=-1, planesTile=-1, planesWide=-1, fused=-1, fusedPlanes=-1;
    vector<pair<int,U>> projections;
    bool planar=false;
    static bool split(U v) { return v==9 || v==11; }
    int twins=-1,slab=-1,warps=-1;
    int winner=-1;
    int deep=-1,shallow=-1;
    int reuse96=-1,halfslab=-1,channels=-1,packedQkv=-1;
    int fixedTwins=-1,fixedGate=-1,shuffleRms=-1,shuffleRope=-1,shuffleAttn=-1;
    int panelpair=-1,lookahead=-1,rowRms=-1,shortAttn=-1;
    int stepEmbed=-1,stepV=-1,stepRo=-1,stepAtt=-1,stepShRo=-1,stepShAtt=-1;
    int localAtt=-1,stepLocal=-1;
    array<pair<int,int>,8> localTree{};
    // Variants after Nearpair inherit its FFN and differ only by these flags.
    enum Options : U { AllPanels=1, MergedGate=2, Key8=4, Prefix8=8,
                       QBits=16, HeadBits=32, JointQK=64, PromptKeysOnly=128 };
    enum QuantPrompt : U { Dot8=88, DotFF=89, Mma8=90, MmaFF=91, Round8=92 };
    static bool allInt(U v) { return v==Dot8 || v==Mma8; }
    static bool isMma(U v) { return v==Mma8 || v==MmaFF; }
    int pack8=-1,round8=-1,dot8=-1,mma8=-1;
    U mmaWidth=0;
    static U options(U v) {
        if(v>=Dot8) v=86; // Match Bridge on decode and all unaffected paths.
        static constexpr U flags[]={
            AllPanels, MergedGate, AllPanels|MergedGate, Key8, Prefix8,
            QBits, HeadBits, JointQK, AllPanels|MergedGate|Key8,
            AllPanels|MergedGate|Prefix8, AllPanels|MergedGate|Prefix8|QBits|HeadBits,
            AllPanels|MergedGate|Prefix8|QBits|PromptKeysOnly, AllPanels|MergedGate|QBits
        };
        return v>74 ? flags[v-75] : 0;
    }
    static U localIndex(U v, bool single) {
        const U flags=options(v);
        if(single && (flags&PromptKeysOnly)) return 4;
        if(flags&Prefix8) return 7;
        if(flags&Key8) return 6;
        return v>=57?4:v-51;
    }
    int mergeGate=-1,qBits=-1,qBitsStep=-1;
    // These arms inherit ribbon except for the three FFN projections.
    enum PromptFF { Base, Wide, Packed, WidePacked, Band, Digits, PairBits, Pitch,
                    BandDigits, BandPair, PromptCount };
    enum GateFF { DefaultGate, Twins, Half };
    struct FFPlan { PromptFF prompt; GateFF gate; bool halfDown; U band=0; };
    static FFPlan feedForward(U v) {
        static constexpr FFPlan plans[]={
            {Wide,DefaultGate,false},{Packed,DefaultGate,false},{WidePacked,DefaultGate,false},
            {Base,Twins,false},{Base,Half,false},{Base,DefaultGate,true},
            {Base,Half,true},{Base,Twins,true},
            {Wide,Twins,false},{Packed,Twins,false},{WidePacked,Twins,false},
            {Band,DefaultGate,false,1},{Band,DefaultGate,false,8},
            {Digits,DefaultGate,false},{PairBits,DefaultGate,false},{Pitch,DefaultGate,false},
            {BandDigits,DefaultGate,false,1},{BandPair,DefaultGate,false,1}
        };
        static_assert(size(plans)==18);
        return v>=57?plans[min(v,74u)-57]:FFPlan{Base,DefaultGate,false};
    }
    int ffPack=-1,ffTwinGate=-1,ffHalfGate=-1,ffHalfDown=-1;
    array<int,PromptCount> ffPrompt;
    U replays=0;
    static bool localScores(U v) { return v==48 || v==49 || v>=51; }
    static bool overlap(U v) { return v==24 || v==31 || v==32 || v>=34; }
    static bool subgroupTree(U v) { return v==26 || v==31 || v==32 || v==42 || v==43 || v>=50; }
    static bool largerTile(U v) { return v==28 || v==32; }
    static bool pairedTile(U v) { return v==38 || v==40; }
    static bool earlyRead(U v) { return v==39 || v==41 || v==46 || v==47 || v==49 || v>=51; }
    static bool bothShort(U v) { return v==37 || (v>=40 && v<=42); }
    static bool registerNorm(U v) { return v==35 || bothShort(v) || v>=44; }
    static bool smallAttention(U v) { return v==36 || bothShort(v); }
    static bool twinRows(U v) { return v==15 || v==18 || v>=20; }
    static bool pairFFN(U v) { return v==10 || v==11 || v==19 || twinRows(v); }
    static bool gpuWinner(U v) { return v>=21; }
    static bool stream(U v) { return v==14 || v==18 || v==19; }
    static bool hostOnly(U v) { return v>=12 && v<=14; }
    vector<Layer> layers;
    vector<int> embeddings,output;
    int last_norm,word,x,norm,update,q,qr,k,att,g,u,mid,logits;
    vector<float> scores;
    U variant=0;
    map<string,double> trace;
    bool tracing=false;
    vector<string> names;
    int allocate(size_t size) {
        require(size<=budget-allocated,"device_budget");
        allocated+=size;
        return d.alloc(size);
    }
    explicit Decoder(const Request& req):r(req),d(req.device),scores(V) {
        ffPrompt.fill(-1);
        uint64_t margin=MiB*(uint64_t(r.reserve)+128);
        // Include aligned weights, full FP32 KV and maximum working tensors.
        uint64_t needed=uint64_t(6500)*MiB+uint64_t(4)*(2*L*KV+8*H+3*F+KV+1)*r.ctx;
        require(d.free_bytes>margin && d.free_bytes-margin>=needed,"device_budget");
        budget=d.free_bytes-margin;
        require(d.max_storage_buffer_range>=chunk*(H/256)*212,"storage_range");
        dot=d.pipeline(shaders::dot128);
        if(d.subgroup_size==32 && d.arithmetic) {
            quick=d.pipeline(shaders::dot32);
            wide=d.pipeline(shaders::wide);
        }
        if(any_of(r.variants.begin(),r.variants.end(),[](U v){return v>=4 && v!=7 && !hostOnly(v) && !allInt(v);}))
            require(d.coop16 || d.coop8,"no_supported_matrix");
        if((d.coop16 || d.coop8 || any_of(r.variants.begin(),r.variants.end(),allInt))
              && any_of(r.variants.begin(),r.variants.end(),[](U v){return v>=4;})) {
            if(d.coop16 || d.coop8) matrix=d.pipeline(d.coop16?shaders::matrix16:shaders::matrix8);
            for (U v:r.variants) {
                if(v>=5 && v!=7 && !hostOnly(v) && !allInt(v)) require(d.coop16,"no_matrix16");
                if(v>=Dot8) {
                    require(d.subgroup_size==32 && d.shuffle && d.arithmetic,"pack_subgroup");
                    if(v==Round8) round8=d.pipeline(shaders::q8Round);
                    else if(pack8<0) pack8=d.pipeline(shaders::q8Pack);
                    if((v==Dot8 || v==DotFF) && dot8<0) {
                        require(d.intDot && d.shared_bytes>=18320,"no_packed_dot");
                        dot8=d.pipeline(shaders::intDot);
                    }
                    if(isMma(v) && mma8<0) {
                        require(d.shaderInt8 && (d.coopInt16 || d.coopInt8),"no_int_matrix");
                        mmaWidth=d.coopInt16?16:8;
                        const bool pad=d.intDepth==32;
                        require(d.shared_bytes>=10240u+4*mmaWidth*(pad?304u:176u),"int_matrix_shared");
                        using namespace shaders;
                        const vector<U>* forms[]={&intMma16,&intMma8,&intMma16Sat,&intMma8Sat,
                            &intMma16Pad,&intMma8Pad,&intMma16PadSat,&intMma8PadSat};
                        mma8=d.pipeline(*forms[4*pad+2*d.intSaturating+(mmaWidth==8)]);
                    }
                }
                if(v==5) vector64=d.pipeline(shaders::vector64);
                if(v==6) panel96=d.pipeline(shaders::panel96);
                if(v==8) compact=d.pipeline(shaders::compact);
                if(split(v) && reorder<0) {
                    reorder=d.pipeline(shaders::reorder);
                    planes16=d.pipeline(shaders::planes16);
                    planesTile=d.pipeline(shaders::planesTile);
                    planesWide=d.pipeline(shaders::planesWide);
                }
                if(pairFFN(v) && !split(v) && fused<0) fused=d.pipeline(shaders::pairWide);
                if(v==11) fusedPlanes=d.pipeline(shaders::pairPlanes);
                if(twinRows(v) && twins<0) twins=d.pipeline(shaders::twins);
                if(largerTile(v) && reuse96<0) {
                    require(d.max_lanes>=384 && d.shared_bytes>=23040,"reuse96_limits");
                    reuse96=d.pipeline(shaders::reuse96);
                }
                if((v==29 || v>=34) && !allInt(v) && halfslab<0) halfslab=d.pipeline(shaders::halfslab);
                if(pairedTile(v) && panelpair<0) {
                    require(d.max_lanes>=384 && d.shared_bytes>=23040,"panelpair_limits");
                    panelpair=d.pipeline(shaders::panelpair);
                }
                if(earlyRead(v) && !allInt(v) && lookahead<0) lookahead=d.pipeline(shaders::lookahead);
                if(registerNorm(v) && rowRms<0) {
                    require(d.max_lanes>=512,"rms_limits");
                    rowRms=d.pipeline(shaders::rowRms);
                }
                if(smallAttention(v) && shortAttn<0) shortAttn=d.pipeline(shaders::shortAttn);
                if(localScores(v) && localAtt<0) localAtt=d.pipeline(shaders::localAttn);
                if(dynamicStep(v) && stepV<0) {
                    stepEmbed=d.pipeline(shaders::stepEmbedding);
                    stepV=d.pipeline(shaders::stepValue);
                    stepRo=d.pipeline(shaders::stepRope);
                    stepAtt=d.pipeline(shaders::stepAttn);
                }
                if(dynamicStep(v) && localScores(v) && stepLocal<0)
                    stepLocal=d.pipeline(shaders::stepLocal);
                if(v==27) channels=d.pipeline(shaders::channels);
                const U flags=options(v);
                if((v==30 || (flags&JointQK)) && packedQkv<0) packedQkv=d.pipeline(shaders::packed);
                if((flags&MergedGate) && !allInt(v) && mergeGate<0) mergeGate=d.pipeline(shaders::ffnMerged);
                if((flags&(QBits|HeadBits)) && qBits<0) qBits=d.pipeline(shaders::q6Bits);
                if((flags&QBits) && qBitsStep<0) qBitsStep=d.pipeline(shaders::q6BitsStep);
                if(v==33) {
                    fixedTwins=d.pipeline(shaders::fixedTwins);
                    fixedGate=d.pipeline(shaders::fixedGate);
                }
                if(subgroupTree(v) && shuffleRms<0) {
                    require(d.shuffle,"shuffle_unsupported");
                    shuffleRms=d.pipeline(shaders::shuffleRms);
                    shuffleRope=d.pipeline(shaders::shuffleRope);
                    shuffleAttn=d.pipeline(shaders::shuffleAttn);
                }
                if(dynamicStep(v) && subgroupTree(v) && stepShRo<0) {
                    stepShRo=d.pipeline(shaders::stepShuffleRope);
                    stepShAtt=d.pipeline(shaders::stepShuffleAttn);
                }
                if(v>=57 && !allInt(v)) {
                    auto ff=feedForward(v);
                    if(ff.gate==Twins && ffTwinGate<0) ffTwinGate=d.pipeline(shaders::ffnTwinGate);
                    if(ff.gate==Half && ffHalfGate<0) ffHalfGate=d.pipeline(shaders::ffnHalfGate);
                    if(ff.halfDown && ffHalfDown<0) ffHalfDown=d.pipeline(shaders::ffnHalfDown);
                    if(ff.prompt!=Base && ffPrompt[ff.prompt]<0) {
                        if(ff.prompt==Packed || ff.prompt==WidePacked) {
                            require(d.storage16,"half_storage_unsupported");
                            if(ffPack<0) ffPack=d.pipeline(shaders::ffnPack);
                        }
                        require(d.shared_bytes>=(ff.prompt==Wide?27648u:
                                ff.prompt==Pitch?20480u:18432u),"ffn_shared");
                        using namespace shaders;
                        const vector<uint32_t>* forms[]={nullptr,&ffnWide,&ffnStorage,&ffnBoth,
                            &ffnBand,&ffnDigits,&ffnPairBits,&ffnPitch,&ffnBandDigits,&ffnBandPair};
                        static_assert(size(forms)==PromptCount);
                        ffPrompt[ff.prompt]=d.pipeline(*forms[ff.prompt]);
                    }
                }
                if(v>=51) for(bool single:{false,true}) {
                    const U idx=localIndex(v,single);
                    if(localTree.at(idx).first!=0) continue;
                    // Static and replay pipelines always use matching math.
                    using namespace shaders;
                    const pair<const vector<U>*,const vector<U>*> forms[]={
                        {&smallShuffle,&stepSmallShuffle},
                        {&duoAttn,&duoStep},
                        {&stripesAttn,&stripesStep},
                        {&weaveAttn,&weaveStep},
                        {&ribbonAttn,&ribbonStep},
                        {&rollAttn,&rollStep},
                        {&key8Attn,&key8Step},
                        {&prefix8Attn,&prefix8Step},
                    };
                    static_assert(size(forms)==tuple_size_v<decltype(localTree)>);
                    auto [normal,dynamic]=forms[idx];
                    localTree.at(idx)={d.pipeline(*normal),d.pipeline(*dynamic)};
                }
                if(v==16 || v==22) {
                    require(d.shared_bytes>=2u*64*136*2,"slab_shared_memory");
                    if(v==16) slab=d.pipeline(shaders::slab);
                }
                if(v==17 || v>=20) {
                    require(d.max_lanes>=256,"workgroup_limit");
                    if(v==22) deep=d.pipeline(shaders::deep);
                    else if(v==23) shallow=d.pipeline(shaders::shallow);
                    else if(!allInt(v) && warps<0) warps=d.pipeline(shaders::warps);
                }
            }
        }
        tile=d.pipeline(shaders::tile);
        embedding=d.pipeline(shaders::embed); rms=d.pipeline(shaders::rms);
        rope=d.pipeline(shaders::rope); attention=d.pipeline(shaders::attention);
        swiglu=d.pipeline(shaders::swiglu);
        if(any_of(r.variants.begin(),r.variants.end(),gpuWinner))
            winner=d.pipeline(shaders::winner);
        ifstream file(filesystem::u8path(r.file),ios::binary|ios::ate);
        require(file.good() && file.tellg()>0,"open_model");
        const uint64_t size=uint64_t(file.tellg());
        size_t index=0;
        vector<unsigned char> raw,aligned;
        auto seek=[&](uint64_t bytes) {
            uint64_t off=r.offsets.at(index++);
            require(off<=size && bytes<=size-off && (off%4)==0,"tensor_extent");
            file.seekg(streamoff(off));
        };
        auto read=[&](size_t bytes) {
            raw.resize(bytes);
            require(bool(file.read(reinterpret_cast<char*>(raw.data()),streamsize(bytes))),"read_model");
        };
        auto floats=[&](U width) {
            size_t bytes=4*width;
            seek(bytes); read(bytes);
            int handle=allocate(bytes); d.upload(handle,raw.data(),bytes); return handle;
        };
        auto packed=[&](U cols,U rows,bool start=true) {
            size_t blocks=size_t(cols/256)*rows;
            if(start) seek(blocks*210);
            read(blocks*210);
            aligned.resize(blocks*212);
            for(size_t b=0;b<blocks;b++) {
                auto* dst=aligned.data()+212*b;
                memcpy(dst,raw.data()+210*b,210);
                dst[210]=0; dst[211]=0;
            }
            int h=allocate(aligned.size());
            d.upload(h,aligned.data(),aligned.size());
            if(start && reorder>=0) {
                require(blocks%32==0,"incomplete_group");
                projections.emplace_back(h,U(blocks/32));
            }
            return h;
        };
        for(auto* table:{&embeddings,&output}) {
            seek(size_t(H/256)*V*210);
            for(U row=0;row<V;row+=chunk) table->push_back(packed(H,min(chunk,V-row),false));
        }
        last_norm=floats(H);
        // All chunk starts are multiples of 192. Only the V projection writes
        // directly into a cache, so only its last tile requires extra capacity.
        const U padded=(r.ctx+63u)/64u*64u;
        for(U l=0;l<L;l++) {
            layers.push_back({packed(H,H),packed(H,KV),packed(H,KV),packed(H,H),
                floats(128),floats(128),floats(H),floats(H),packed(H,F),packed(H,F),packed(F,H),
                allocate(size_t(r.ctx)*KV*4),allocate(size_t(padded)*KV*4)});
        }
        require(index==r.offsets.size(),"tensor_count");
        auto work=[&](U dim){return allocate(size_t(dim)*min(192u,padded)*4);};
        x=work(H); norm=work(H); update=work(H); q=work(H); qr=work(H); k=work(KV);
        att=work(H); g=work(F); u=work(F); mid=work(F);
        logits=allocate(V*4); word=allocate(192u*4);
        if(winner>=0 && r.bench) checkWinner();
        if(pack8>=0 || round8>=0) checkQuant();
    }
    void packInput(int in,int out,U cols,U n,bool roundOnly=false) {
        d.run(roundOnly?round8:pack8,{0,in,out},{cols,0,n},(cols*n+511u)/512u);
    }
    void quantProject(bool mma,int w,int a,int out,U cols,U rows,U n,U dst=0,bool finish=true) {
        U gx=mma?(n+63)/64:(n+31)/32;
        U gy=mma?rows/(4*mmaWidth):rows/32;
        d.run(mma?mma8:dot8,{w,a,out},{cols,rows,n,0,dst},gx,gy,1,finish);
    }
    void checkQuant() {
        // Independent Q6_K encoder and exact dyadic oracle. Exercise both
        // halves of each block, signed scales, zero groups and a short tile.
        constexpr U cols=512, rows=64, n=35, dst=64;
        vector<U> weights(rows*2*53), expected(n*cols/32*9);
        vector<float> raw(n*cols), rounded(n*cols);
        auto code=[](U row,U j){return int((row*13+j*7+(j>>5)*row+(j>>8)*19)%64)-32;};
        auto scale=[](U row,U j){return int((row+(j%256/16)*3+j/256*7)%7)-3;};
        for(U row=0;row<rows;++row) for(U j=0;j<cols;++j) {
            U *block=weights.data()+(row*2+j/256)*53;
            auto *bytes=reinterpret_cast<unsigned char*>(block);
            U h=(j/128)%2, part=(j/32)%4, lane=j%32, z=U(code(row,j)+32);
            bytes[h*64+(part%2)*32+lane]|=(z&15)<<((part/2)*4);
            bytes[128+h*32+lane]|=(z>>4)<<(part*2);
            bytes[192+(j/16)%16]=static_cast<unsigned char>(scale(row,j));
            block[52]=j<256?0x3800u:0x3400u;
        }
        for(U i=0;i<n*cols;++i) {
            U id=i/32, lane=i%32;
            float s=id%17==0?0.f:(id%3==0?1.f:.5f);
            int z=s==0?0:(lane==id%32?(id%2?127:-127):int((i*59+id*11)%253)-126);
            rounded[i]=z*s;
            raw[i]=rounded[i]+(lane==id%32?0.f:s*.125f);
            expected[id*9+lane/4]|=(U(z)&255u)<<(8*(lane%4));
            memcpy(&expected[id*9+8],&s,sizeof(s));
        }
        d.upload(u,raw.data(),raw.size()*4);
        if(pack8>=0) {
            vector<U> got(expected.size());
            d.upload(g,weights.data(),weights.size()*4);
            d.begin();
            packInput(u,mid,cols,n);
            d.finish_read(mid,got.data(),got.size()*4);
            require(got==expected,"activation_oracle");
            for(bool mma:{false,true}) if((mma?mma8:dot8)>=0) {
                vector<float> result(dst+rows*n);
                d.begin();
                quantProject(mma,g,mid,att,cols,rows,n,dst);
                d.finish_read(att,result.data(),result.size()*4);
                for(U t=0;t<n;++t) for(U row=0;row<rows;++row) {
                    float total=0;
                    for(U j=0;j<cols;++j)
                        total+=rounded[t*cols+j]*code(row,j)*scale(row,j)*(j<256?.5f:.25f);
                    require(result[dst+t*rows+row]==total,mma?"mma_oracle":"dot_oracle");
                }
            }
        }
        if(round8>=0) {
            d.begin();
            packInput(u,0,cols,n,true);
            d.finish_read(u,raw.data(),raw.size()*4);
            require(raw==rounded,"roundtrip_oracle");
        }
    }
    void selectWinner(U count) {
        // Both FFN buffers are dead after the head. Up to 512 partial winners.
        constexpr U groups=(V+511)/512;
        static_assert(groups<=512 && 2*groups<=F);
        d.run(winner,{logits,mid},{count,0},(count+511)/512);
        d.run(winner,{mid,g},{(count+511)/512,1},1);
    }
    void checkWinner() {
        vector<U> values(V,0xbf800000u);
        auto check=[&](U count,U id,U key) {
            array<U,2> result{};
            d.upload(logits,values.data(),count*4);
            d.begin();
            selectWinner(count);
            d.finish_read(g,result.data(),sizeof(result));
            require(result[0]==key && result[1]==id,"winner_mismatch");
        };
        values[127]=0x80000000u; values[128]=0;
        check(512,127,0x80000000u);
        values[512]=1; values[V-1]=1;
        check(V,512,0x80000001u);
        values[V-1]=0x7f7fffffu;
        check(V,V-1,0xff7fffffu);
        values[0]=0x80000001u;
        check(127,0,0x7ffffffeu);
        for(U bad:{0x7fc00000u,0x7f800000u,0xff800000u}) {
            values[512]=bad;
            check(V,512,0xffffffffu);
        }
    }
    void mark(const char *key) {
        if(tracing) { d.mark(); names.emplace_back(key); }
    }
    // Reorder only projections. All arms share the same allocation and source file.
    double layout(bool target) {
        if(target==planar) return 0;
        array<U,1696*2> before{},after{};
        if(r.bench) d.read(layers.front().gate,before.data(),sizeof(before));
        auto start=Clock::now();
        d.begin();
        for(auto [handle,groups]:projections)
            d.run(reorder,{handle},{target?0u:1u},groups);
        d.finish();
        double ms=elapsed(start);
        if(r.bench) {
            d.read(layers.front().gate,after.data(),sizeof(after));
            const auto& blocks=target?before:after;
            const auto& fields=target?after:before;
            for(U offset:{0u,1696u}) {
                U j=offset;
                for(U width:{32u,16u,4u,1u}) {
                    U field=width==32?0:width==16?32:width==4?48:52;
                    for(U b=0;b<32;b++)
                        for(U k=0;k<width;k++)
                            require(blocks[offset+53*b+field+k]==fields[j++],"layout_mismatch");
                }
            }
        }
        planar=target;
        return ms;
    }
    void project(int weight,int input,int result,U cols,U rows,U n,U src=0,U dst=0,bool finish=true) {
        const array<U,16> params={cols,rows,n,src,dst};
        auto dispatch=[&](int pipeline,U gx,U gy=1){
            d.run(pipeline,{weight,input,result},params,gx,gy,1,finish);
        };
        if(variant>=7 && matrix>=0 && n>=16) {
            if(options(variant)&AllPanels) {
                // Q/K/V/O. FFN is launched separately and head is always n=1.
                // One row tile per Z slice, including V's padded cache stores.
                d.run(ffPrompt[BandPair],{weight,input,result},params,1,(n+63)/64,rows/64,finish);
                return;
            }
            int kernel=planar?planes16:(variant==8?compact:matrix);
            if(variant==16) kernel=slab;
            if(variant==17 || variant>=20)
                kernel=variant==22?deep:variant==23?shallow:warps;
            // The original workspace and V-cache round to 64 rows. Only
            // select a 96-row tile if its masked stores fit that exact extent.
            if(variant==29 || variant>=34) kernel=earlyRead(variant)?lookahead:halfslab;
            if((largerTile(variant) || pairedTile(variant)) && ((n+95)/96)*96<=((n+63)/64)*64)
                dispatch(pairedTile(variant)?panelpair:reuse96,rows/64,(n+95)/96);
            else dispatch(kernel,rows/64,(n+63)/64);
        } else if(variant==6 && n%96==0) {
            dispatch(panel96,rows/64,n/96);
        } else if(variant==5 && n%64==0) {
            dispatch(vector64,rows/64,n/64);
        } else if(variant>=4 && matrix>=0 && n%64==0) {
            dispatch(matrix,rows/64,n/64);
        } else if(variant && n>=8) {
            dispatch(planar?planesTile:tile,rows/64,(n+31)/32);
        } else if(variant==25 && n==1 && rows==KV) {
            dispatch(wide,rows);
        } else if(variant==27 && n==1 && cols==H && rows<=H && !src) {
            dispatch(channels,rows/4);
        } else if(twinRows(variant) && n==1 && rows%2==0) {
            const U flags=options(variant);
            const bool bits=cols==H && (flags&(rows<=H?QBits:HeadBits));
            dispatch(bits?qBits:(variant==33 && cols==H?fixedTwins:twins),rows/2);
        } else {
            int reader=variant==2?quick:(variant>=3 && wide>=0?wide:dot);
            if(planar && result!=logits) reader=planesWide;
            dispatch(reader,rows,n);
        }
    }
    U forward(U pos,const U* tokens,U n,bool getLogits,bool ordinary=false) {
        require(n && n<=192 && n+pos<=r.ctx,"token_range");
        array<U,2> result{};
        const bool step=dynamicStep(variant) && n==1 && getLogits && !ordinary && !tracing;
        const bool local=localScores(variant) && pos+n<=256;
        // All resources, weights and context are immutable for this decoder.
        // Only the token and position change inside each command sequence.
        if(step) {
            const U key=variant==44?0:2*variant+U(local);
            if(d.begin_decode(key,word,tokens[0],pos,result)) {
                ++replays;
                require(result[0]!=0xffffffffu && result[1]<V,"nonfinite");
                return result[1];
            }
        }
        if(n>1) d.upload(word,tokens,n*4);
        if(!step) d.begin();
        names.clear();
        if(tracing) d.mark();
        for(U i=0;i<embeddings.size();i++) {
            if(n==1 && !step && tokens[0]/chunk!=i) continue;
            // Replay includes all chunks. Only the chunk owning the ID stores.
            d.run(step?stepEmbed:embedding,{embeddings[i],word,x,0,word},
                  {H,V,n,0,0,i*chunk,min(chunk,V-i*chunk),tokens[0]},H/512,n,1,!step || i+1==embeddings.size());
        }
        mark("embed");
        const bool independent=overlap(variant);
        const U flags=options(variant);
        const bool joint=(flags&JointQK) && n==1;
        const bool packed=(variant==30 && n==1) || joint;
        const int normKernel=registerNorm(variant)?rowRms:(subgroupTree(variant)?shuffleRms:rms);
        const bool tree=subgroupTree(variant);
        const int ropeKernel=step?(tree?stepShRo:stepRo):(tree?shuffleRope:rope);
        int attKernel=step?(tree?stepShAtt:stepAtt):(tree?shuffleAttn:attention);
        if(local) {
            auto paths=tree?localTree.at(localIndex(variant,n==1)):make_pair(localAtt,stepLocal);
            attKernel=step?paths.second:paths.first;
        }
        if(smallAttention(variant) && pos+n<=256) attKernel=shortAttn;
        const auto ff=feedForward(variant);
        const bool intAll=n>=16 && allInt(variant);
        const bool intFF=n>=16 && variant>=Dot8 && variant<=MmaFF;
        const bool rounding=n>=16 && variant==Round8;
        const bool mma=isMma(variant);
        for(U l=0;l<L;l++) {
            const auto& b=layers[l];
            d.run(normKernel,{x,b.an,norm,update},{H,0,0,l!=0?1u:0u},n);
            if(rounding) packInput(norm,0,H,n,true);
            if(intAll) {
                // Q/K/V share one packed activation image in dead gate scratch.
                packInput(norm,g,H,n);
                quantProject(mma,b.q,g,q,H,H,n,0,false);
                quantProject(mma,b.k,g,k,H,KV,n,0,false);
                quantProject(mma,b.v,g,b.vc,H,KV,n,pos*KV);
            } else if(packed) {
                // Q workspace is at least 128 rows; one Q and one K fit.
                // Replay keeps V separate so its cache position comes from word.
                d.run(packedQkv,{b.q,norm,q,b.k,b.v,b.vc},{H,H,1,0,pos*KV},
                      (H+(joint?1u:2u)*KV)/2,1,1,!joint);
            } else {
                project(b.q,norm,q,H,H,n,0,0,!independent);
                project(b.k,norm,k,H,KV,n,0,0,!independent);
            }
            if(!intAll && (!packed || joint)) {
                if(step) d.run((flags&QBits)?qBitsStep:stepV,{b.v,norm,b.vc,0,word},{H,KV,1},KV/2);
                else project(b.v,norm,b.vc,H,KV,n,0,pos*KV);
            }
            mark("qkv");
            d.run(ropeKernel,{q,b.qn,qr,0,word},{H,pos,r.ctx,0},32,n,1,!independent);
            d.run(ropeKernel,{packed?q:k,b.kn,b.kc,0,word},{KV,pos,r.ctx,packed?2u:1u},8,n);
            d.run(attKernel,{qr,b.kc,att,b.vc,word},{H,pos,r.ctx},32,n);
            mark("attention");
            if(rounding) packInput(att,0,H,n,true);
            if(intAll) {
                packInput(att,g,H,n);
                quantProject(mma,b.o,g,update,H,H,n);
            } else project(b.o,att,update,H,H,n);
            d.run(normKernel,{x,b.fn,norm,update},{H,0,0,1},n);
            mark("out_norm");
            if(intFF) {
                // att is dead; after SwiGLU g is large enough for Q8 down inputs.
                packInput(norm,att,H,n);
                quantProject(mma,b.gate,att,g,H,F,n,0,false);
                quantProject(mma,b.up,att,u,H,F,n);
                d.run(swiglu,{g,u,mid},{},n*(F/128));
                packInput(mid,g,F,n);
                quantProject(mma,b.down,g,update,F,H,n);
                mark("ffn");
                continue;
            }
            if(n>=16 && ff.prompt!=Base) {
                if(rounding) packInput(norm,0,H,n,true);
                const bool pack=ff.prompt==Packed || ff.prompt==WidePacked;
                const U width=(ff.prompt==Wide || ff.prompt==WidePacked)?128:64;
                const U tiles=(n+63)/64;
                const int kernel=ffPrompt[ff.prompt];
                // att is dead after the output projection. g dies after
                // SwiGLU. Both have room for the padded half-width image.
                if(pack) d.run(ffPack,{0,norm,att},{H,0,n},tiles*H/8);
                const int input=pack?att:norm;
                static_assert(H%512==0 && F%512==0);
                auto mat=[&](int weight,int src,int dst,U cols,U rows,bool finish=true) {
                    const U gx=ff.band?ff.band:rows/width;
                    d.run(kernel,{weight,src,dst},{cols,rows,n},gx,tiles,rows/(width*gx),finish);
                };
                if(flags&MergedGate) {
                    d.run(mergeGate,{b.gate,input,mid,b.up},{H,F,n},1,tiles,F/32);
                } else {
                    mat(b.gate,input,g,H,F,false);
                    mat(b.up,input,u,H,F);
                    d.run(swiglu,{g,u,mid},{},n*(F/128));
                }
                if(rounding) packInput(mid,0,F,n,true);
                if(pack) d.run(ffPack,{0,mid,g},{F,0,n},tiles*F/8);
                mat(b.down,pack?g:mid,update,F,H);
                mark("ffn");
                continue;
            }
            if(n==1 && pairFFN(variant)) {
                int gate=variant==33?fixedGate:(planar?fusedPlanes:fused);
                if(ff.gate==Twins) gate=ffTwinGate;
                if(ff.gate==Half) gate=ffHalfGate;
                d.run(gate,{b.gate,norm,mid,b.up},{H,F,1},ff.gate==Twins?F/2:F);
            } else {
                project(b.gate,norm,g,H,F,n,0,0,!independent);
                project(b.up,norm,u,H,F,n);
                d.run(swiglu,{g,u,mid},{},n*(F/128));
            }
            if(n==1 && ff.halfDown) d.run(ffHalfDown,{b.down,mid,update},{F,H,1},H/2);
            else project(b.down,mid,update,F,H,n);
            mark("ffn");
        }
        if(getLogits) {
            d.run(normKernel,{x,last_norm,norm,update},{H,0,0,1},n);
            for(U i=0;i<output.size();i++)
                project(output[i],norm,logits,H,min(chunk,V-i*chunk),1,(n-1)*H,i*chunk,
                        !independent || i+1==output.size());
            mark("head");
        }
        bool gpuTop=getLogits && gpuWinner(variant);
        bool sameSubmit=getLogits && (variant==13 || stream(variant));
        if(gpuTop) {
            selectWinner(V);
            mark("winner");
            d.finish_read(g,result.data(),sizeof(result));
            require(result[0]!=0xffffffffu && result[1]<V,"nonfinite");
        } else if(sameSubmit) d.finish_read(logits,scores.data(),V*4);
        else d.finish();
        if(tracing && d.timestamps) {
            require(names.size()==d.times_ms.size(),"timestamp_count");
            string prefix=n==1?"decode_":"prompt_";
            for(size_t i=0;i<names.size();i++) trace[prefix+names[i]]+=d.times_ms[i];
        }
        if(!getLogits) return 0;
        // Spot check both prompt and decode against the original CPU argmax
        // in the separate profile replay, never inside the timed generation.
        if(gpuTop && !tracing) return result[1];
        if(gpuTop || !sameSubmit) d.read(logits,scores.data(),V*4);
        U best=0;
        for(U j=0;j<V;j++) {
            require(isfinite(scores[j]),"nonfinite");
            if(scores[j]>scores[best]) best=j;
        }
        if(gpuTop) require(result[1]==best,"winner_mismatch");
        return best;
    }
    void checkReplay() {
        // Exercise the score-storage transition with IDs from different
        // embedding chunks. Compare all logits, outside benchmark timers.
        const U probe[]={0,chunk+1,3*chunk+2,V-1};
        auto replayed=replays;
        array<U,4> choices{};
        auto prime=[&](){
            forward(0,r.tokens.data(),192,false);
            forward(192,r.tokens.data()+192,62,false);
        };
        prime();
        for(U j=0;j<4;++j) choices[j]=forward(254+j,probe+j,1,true);
        U expected=variant==44?0:(localScores(variant)?2:3);
        require(replays-replayed==expected,"replay_not_exercised");
        vector<float> last(V);
        d.read(logits,last.data(),V*4);
        prime();
        for(U j=0;j<4;++j)
            require(choices[j]==forward(254+j,probe+j,1,true,true),"replay_token_mismatch");
        d.read(logits,scores.data(),V*4);
        require(memcmp(last.data(),scores.data(),V*4)==0,"replay_logits_mismatch");
    }
    U prefill() {
        U first=0;
        for(U pos=0;pos<r.n;pos+=192) {
            U n=min(192u,r.n-pos);
            first=forward(pos,r.tokens.data()+pos,n,pos+n==r.n);
        }
        return first;
    }
    string kernelCounts() {
        map<string,U> counts;
        for(size_t id=0;id<d.programs.size();++id)
            if(d.launches[id]) counts[shaders::name(d.programs[id])]+=d.launches[id];
        ostringstream s;
        s<<"{";
        bool first=true;
        for(const auto& entry:counts) {
            s<<(first?"":",")<<escaped(entry.first)<<":"<<entry.second;
            first=false;
        }
        s<<"}";
        return s.str();
    }
    string sample(bool forced,U take) {
        fill(d.launches.begin(),d.launches.end(),0);
        const auto start=Clock::now();
        vector<U> out={prefill()};
        double prompt_ms=elapsed(start);
        const auto prompt_counts=d.launches;
        fill(d.launches.begin(),d.launches.end(),0);
        const auto decode=Clock::now();
        auto ended=[&]{return find(r.stop.begin(),r.stop.end(),out.back())!=r.stop.end();};
        for(U i=0;i<take && (forced || !ended());i++) {
            U token=forced?r.tokens[r.n+i]:out.back();
            out.push_back(forward(r.n+i,&token,1,true));
        }
        double decode_ms=elapsed(decode);
        ostringstream s;
        s<<setprecision(10)<<"{\"prefill_ms\":"<<prompt_ms<<",\"decode_ms\":"<<decode_ms
         <<",\"finish\":\""<<(ended()?"eog":"length")<<"\",\"predictions\":[";
        for(size_t i=0;i<out.size();i++) s<<(i?",":"")<<out[i];
        s<<"],\"kernel_dispatches\":{\"decode\":"<<kernelCounts();
        d.launches=prompt_counts;
        s<<",\"prefill\":"<<kernelCounts()<<"}}";
        return s.str();
    }
    void reset_request() {
        vector<int> mutable_buffers={word,x,norm,update,q,qr,k,att,g,u,mid,logits};
        for(const auto& layer:layers) {
            mutable_buffers.push_back(layer.kc);
            mutable_buffers.push_back(layer.vc);
        }
        d.clear_request(mutable_buffers);
        fill(scores.begin(),scores.end(),0.0f);
        trace.clear();
        names.clear();
        replays=0;
    }
    string report(double load_ms) {
        ostringstream s;
        s<<setprecision(10)<<"{\"device\":"<<escaped(d.name)<<",\"api\":\"direct\",\"allocated_bytes\":"
         <<allocated<<",\"free_before\":"<<d.free_bytes<<",\"load_ms\":"<<load_ms
         <<",\"matrix_width\":"<<(d.coop16?16:(d.coop8?8:0))
         <<",\"int_matrix_width\":"<<(d.coopInt16?16:(d.coopInt8?8:0))
         <<",\"int_matrix_k\":"<<d.intDepth
         <<",\"int_matrix_saturating\":"<<(d.intSaturating?"true":"false")
         <<",\"packed_dot\":"<<(d.intDot?"true":"false")
         <<",\"packed_dot_accelerated\":"<<(d.intDotPackedSignedAccelerated?"true":"false")
         <<",\"timestamps\":"<<(d.timestamps?"true":"false")<<",\"variants\":{";
        vector<float> reference;
        for(size_t i=0;i<r.variants.size();i++) {
            variant=r.variants[i];
            require(variant<2 || variant==7 || hostOnly(variant) || quick>=0,"subgroup_unsupported");
            static const char* labels[]={"plain","tiled","fast","wide","matrix","vector","panel","adaptive","compact",
                                         "planes","pair","combined","reuse","submit","stream",
                                         "twins","slab","warps","pipeline","fused",
                                         "joined","winner","deep","shallow",
                                         "overlap","spread","shuffle","channels","reuse96",
                                         "halfslab","packed","layered","together","fixed",
                                         "hybrid","rowrms","short","quickstep","panelpair",
                                         "lookahead","rapid","eager","sprint","ladder",
                                         "record","replay","ahead","fly","local","relay","roof","cascade",
                                         "duo","stripes","weave","ribbon","roll",
                                         "broad","halfinput","broadhalf","gateduo","gate64","down64",
                                         "narrowpair","duodown","broadduo","halfduo","bothduo",
                                         "nearby","band8","digits","pairbits","pitch80","neardigits","nearpair",
                                         "panelall","gateprompt","allgate","key8","prefix8","qbits",
                                         "headbits","jointqk","mixkey","mixprefix","mixbits",
                                         "bridge","bridgeplain","dot8","dotff","mma8","mmaff","round8"};
            s<<(i?",":"")<<escaped(labels[variant])<<":{";
            d.reuse_descriptors(variant==12 || stream(variant));
            s<<"\"layout_ms\":"<<layout(split(variant))<<",";
            if(r.bench) {
                sample(true,1);
                if(variant==7 || hostOnly(variant)) {
                    if(reference.empty()) reference=scores;
                    else require(memcmp(reference.data(),scores.data(),V*4)==0,"host_logits_mismatch");
                }
                auto one=sample(true,r.steps);
                auto two=sample(true,r.steps);
                s<<"\"runs\":["<<one<<","<<two<<"],";
                auto start=Clock::now();
                forward(0,r.tokens.data(),191,true);
                const double partial=elapsed(start);
                const U boundary=forward(191,r.tokens.data()+191,1,true);
                s<<"\"partial_ms\":"<<partial<<",\"boundary\":"<<boundary<<",";
                // Cross the CLI chunk boundary using real suffixes of the same sequence.
                s<<"\"tail_choices\":[";
                for (U tail:{1u,31u,64u}) {
                    forward(0,r.tokens.data(),r.n,false);
                    s<<(tail==1?"":",")<<forward(r.n,r.tokens.data()+r.n,tail,true);
                }
                s<<"],";
            }
            s<<"\"greedy\":"<<sample(false,r.bench?31:r.steps-1);
            if(r.bench && dynamicStep(variant)) {
                checkReplay();
                s<<",\"replayed_steps\":"<<replays;
            }
            replays=0;
            trace.clear();
            if(r.profile) {
                tracing=true;
                U token=prefill();
                if(r.n<r.ctx) forward(r.n,&token,1,true);
                tracing=false;
            }
            s<<",\"profile_ms\":{";
            bool comma=false;
            for(const auto& item:trace) {
                s<<(comma?",":"")<<escaped(item.first)<<":"<<item.second;
                comma=true;
            }
            s<<"}}";
        }
        s<<"}}";
        return s.str();
    }
};
int main() {
    try {
        Request request;
        auto start=Clock::now();
        Decoder model(request);
        if(!request.resident) cout<<model.report(elapsed(start))<<endl;
        else {
            uint64_t sequence=0;
            do {
                auto reply=model.report(sequence?0.0:elapsed(start));
                const auto clearing=Clock::now();
                model.reset_request();
                fill(request.tokens.begin(),request.tokens.end(),0u);
                reply.pop_back();
                cout<<reply<<",\"request_index\":"<<++sequence<<",\"reset_ms\":"
                    <<elapsed(clearing)<<"}"<<endl;
                require(bool(cout),"resident_write");
            } while(request.next());
        }
        return 0;
    } catch(const exception& e) {
        string code=e.what();
        if(code.size()>64 || code.find_first_not_of("abcdefghijklmnopqrstuvwxyz_")!=string::npos)
            code="direct_runtime";
        cout<<"{\"error\":"<<escaped(code)<<"}"<<endl;
        return 1;
    }
}
