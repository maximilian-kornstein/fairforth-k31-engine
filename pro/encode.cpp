// Experimental CPU reference for full-width K3.1 MXFP4 -> TVM10.
// Little-endian machines. Input is one packed matrix followed by its E8M0 scales.
#include "llama-f5vb-bank.h"
#include "f5t-tvm10-tables.h"
#include <fstream>
#include <iostream>
#include <numeric>
#if defined(__AVX512F__) && !defined(FAIRFORTH_REFERENCE)
#include <immintrin.h>
#endif
#include <random>
#include <string>

using namespace f5vb_bank;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
static float tables[18432];

static uint32_t allocate(Bytes &out, unsigned n) {
    uint32_t start = out.size();
    out.resize(a64(start+n));
    return start;
}

// For a new state s, the incoming states have suffix s >> B. Minimize
// once per suffix, then add each possible state's vector distortion.
template<int V, int B>
static float trellis(const float *x, unsigned m, const float *table,
                     uint16_t *path, std::vector<uint16_t> &back) {
    constexpr int N = 1024 >> B;
    float cost[1024] = {}, best[N];
    const int steps=m/V;
    for (int i=0; i<steps; ++i) {
        auto prev = back.data()+i*N;
        for (int j=0; j<N; ++j) { best[j]=cost[j]; prev[j]=j; }
        for (int t=N; t<1024; t+=N)
            for (int j=0; j<N; ++j) if (cost[t+j] < best[j]) {
                best[j]=cost[t+j]; prev[j]=t+j;
            }
        for (int s=0; s<1024; ++s) {
            float err=0;
            for (int a=0; a<V; ++a) {
                float diff=x[i*V+a]-table[s*V+a];
                err+=diff*diff;
            }
            cost[s]=best[s>>B]+err;
        }
    }
    int state=std::min_element(cost,cost+1024)-cost;
    for (int i=steps-1; i>=0; --i) {
        path[i]=state;
        state=back[i*N+(state>>B)];
    }
    double xy=0, yy=0;
    for (int i=0; i<steps; ++i) for(int a=0;a<V;++a) {
        const double y=table[path[i]*V+a];
        xy+=x[i*V+a]*y; yy+=y*y;
    }
    return yy ? float(xy/yy) : 0;
}

static Floats transform(const Bytes &src, unsigned m, unsigned d, Bytes &out, const RecHdr &h) {
    unsigned w=d&-d, q=d/w;
    std::mt19937 rng(710);
    for(unsigned i=0;i<d/8;i++) out[h.off_signs+i]=uint8_t(rng());
    float mix[49]={};
    for(unsigned i=0;i<q;i++) for(unsigned j=0;j<q;j++)
        mix[i*q+j]=float(std::sqrt((i?2.:1.)/q)*std::cos(3.141592653589793*(j+.5)*i/q));
    memcpy(out.data()+h.off_mix,mix,sizeof(mix));
    constexpr float levels[]={0,.5,1,1.5,2,3,4,6};
    Floats result(m*d), row(d);
    for(unsigned r=0;r<m;r++) {
        for(unsigned j=0;j<d;j++) {
            const auto i=r*d+j;
            int code=(src[i/2]>>(4*(i%2)))&15;
            int exp=src[m*d/2+i/32];
            if(exp==255) throw std::runtime_error("invalid MXFP4 scale");
            float x=std::ldexp(levels[code&7],exp-127);
            bool neg=(out[h.off_signs+j/8]>>(7-j%8))&1;
            row[j]=(neg!=bool(code&8))?-x:x;
        }
        for(unsigned step=1;step<w;step*=2)
            for(unsigned j=0;j<d;j+=2*step) for(unsigned k=j;k<j+step;k++) {
                float a=row[k],b=row[k+step];
                row[k]=a+b; row[k+step]=a-b;
            }
        for(unsigned i=0;i<q;i++) for(unsigned k=0;k<w;k++) {
            float y=0;
            for(unsigned j=0;j<q;j++) y+=mix[i*q+j]*row[j*w+k];
            result[(i*w+k)*m+r]=y/std::sqrt(float(w));
        }
    }
    return result;
}

// Structure-of-arrays layout avoids gather instructions in the state loop.
// Keep the reference path above for bit-for-bit reproduction of the first pilot.
struct Encoded {
    std::vector<uint16_t> states;
    float scale = 0;
    double error = 0;
};
alignas(64) static float lanes[7][4][1024];

template<int V, int B>
static Encoded evaluate(const float *x, int m, unsigned cls, float rms, std::vector<uint16_t> &back) {
    constexpr int N = 1024 >> B;
    alignas(64) float cost[1024] = {}, best[N];
    auto &lut = lanes[cls];
    const int steps=m/V;
    for(int i=0;i<steps;++i) {
        auto *prev=back.data()+i*N;
#if defined(FAIRFORTH_REFERENCE) || !defined(__AVX512F__)
        for(int j=0;j<N;++j) {best[j]=cost[j]; prev[j]=j;}
        for(int t=N;t<1024;t+=N) {
            #pragma omp simd
            for(int j=0;j<N;++j) {
                const float candidate=cost[t+j];
                if(candidate<best[j]) {best[j]=candidate; prev[j]=uint16_t(t+j);}
            }
        }
#else
        // Four independent minima shorten the dependency chain. Each quarter is
        // contiguous. Strict comparisons in ascending order keep the first tie.
        static_assert(256 % N == 0, "incompatible trellis width");
        static_assert(N % 16 == 0, "expected a whole SIMD vector");
        for(int j=0;j<N;j+=16) {
            __m512 vals[4];
            __m512i idx[4];
            for(int q=0;q<4;++q) {
                vals[q]=_mm512_load_ps(cost+q*256+j);
                idx[q]=_mm512_set1_epi32(q*256);
            }
            for(int t=N;t<256;t+=N) {
                for(int q=0;q<4;++q) {
                    const __m512 cand=_mm512_load_ps(cost+q*256+t+j);
                    const __mmask16 take=_mm512_cmp_ps_mask(cand,vals[q],_CMP_LT_OQ);
                    vals[q]=_mm512_min_ps(cand,vals[q]);
                    idx[q]=_mm512_mask_mov_epi32(idx[q],take,_mm512_set1_epi32(q*256+t));
                }
            }
            for(int q=1;q<4;++q) {
                const __mmask16 take=_mm512_cmp_ps_mask(vals[q],vals[0],_CMP_LT_OQ);
                vals[0]=_mm512_min_ps(vals[q],vals[0]);
                idx[0]=_mm512_mask_mov_epi32(idx[0],take,idx[q]);
            }
            const auto cols=_mm512_add_epi32(_mm512_set1_epi32(j),
                _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
            _mm512_store_ps(best+j,vals[0]);
            _mm256_storeu_si256((__m256i *)(prev+j),_mm512_cvtepi32_epi16(_mm512_add_epi32(idx[0],cols)));
        }
#endif
        float z[V];
        for(int a=0;a<V;++a) z[a]=x[i*V+a]/rms;
#if defined(__AVX512F__) && !defined(FAIRFORTH_REFERENCE)
        for(int j=0;j<1024;j+=16) {
            __m512 err=_mm512_setzero_ps();
            for(int a=0;a<V;++a) {
                auto diff=_mm512_sub_ps(_mm512_set1_ps(z[a]),_mm512_load_ps(lut[a]+j));
                err=_mm512_add_ps(err,_mm512_mul_ps(diff,diff));
            }
            if constexpr (B>=4) {
                _mm512_store_ps(cost+j,_mm512_add_ps(_mm512_set1_ps(best[j>>B]),err));
            } else {
                static_assert(B==2);
                const float *p=best+(j>>B);
                const auto prefix=_mm512_setr_ps(p[0],p[0],p[0],p[0],p[1],p[1],p[1],p[1],
                                                 p[2],p[2],p[2],p[2],p[3],p[3],p[3],p[3]);
                _mm512_store_ps(cost+j,_mm512_add_ps(prefix,err));
            }
        }
#else
        for(int j=0;j<N;++j) {
            const float prefix=best[j];
            #pragma omp simd
            for(int k=0;k<(1<<B);++k) {
                const int s=(j<<B)+k;
                float err=0;
                for(int a=0;a<V;++a) {
                    const float diff=z[a]-lut[a][s];
                    err+=diff*diff;
                }
                cost[s]=prefix+err;
            }
        }
#endif
    }
    Encoded fit;
    fit.states.resize(steps);
    int state=std::min_element(cost,cost+1024)-cost;
    for(int i=steps-1;i>=0;--i) {
        fit.states[i]=state;
        state=back[i*N+(state>>B)];
    }
    double xy=0, yy=0;
    for(int i=0;i<steps;i++) for(int a=0;a<V;++a) {
        const double y=lut[a][fit.states[i]];
        xy+=x[i*V+a]*y; yy+=y*y;
    }
    fit.scale=yy ? float(xy/yy) : 0.f;
    // Omit ||x||^2 as we only compare fits for the same column.
    fit.error=fit.scale*(yy*fit.scale-2*xy);
    return fit;
}

static Encoded fit_column(const float *x, unsigned m, unsigned cls, float rms, std::vector<uint16_t> &back) {
    switch(cls) {
        case 1: return evaluate<4,2>(x,m,cls,rms,back);
        case 2: return evaluate<4,4>(x,m,cls,rms,back);
        case 3: return evaluate<4,6>(x,m,cls,rms,back);
        case 4: return evaluate<2,4>(x,m,cls,rms,back);
        case 5: return evaluate<2,5>(x,m,cls,rms,back);
        default: throw std::runtime_error("unsupported class");
    }
}

int main(int argc,char **argv) try {
    if((argc!=4 && argc!=6) || (std::string(argv[1])!="gate" && std::string(argv[1])!="up" && std::string(argv[1])!="down"))
        throw std::runtime_error("usage: encode gate|up|down source.bin output.f5t [low_class high_columns]");
    const bool down=std::string(argv[1])=="down";
    const unsigned m=down?3584:3072, d=down?3072:3584;
    Bytes src(m*d/2+m*d/32),out(64);
    std::ifstream file(argv[2],std::ios::binary);
    if(!file.read((char*)src.data(),src.size()) || file.peek()!=EOF) throw std::runtime_error("wrong source size");
    for(unsigned i=0;i<18432;i++) {
        _Float16 f;
        memcpy(&f,&tvm10_table_half[i],2); tables[i]=float(f);
    }
    const bool adaptive=argc==6;
    const unsigned first=adaptive?std::stoul(argv[4]):(down?4:3);
    const unsigned high=adaptive?std::stoul(argv[5]):(down?1014:2079);
    if(first<1 || first>4 || high>=d) throw std::runtime_error("invalid allocation");
    for(int cls=1;cls<=5;++cls) for(int a=0;a<TVM10_V[cls];++a)
        for(int i=0;i<1024;++i)
            lanes[cls][a][i]=tables[TVM10_OFF[cls]+i*TVM10_V[cls]+a];
    RecHdr h{};
    memcpy(h.magic,"F5T1",4);
    h.version=3; h.m=m; h.d=d; h.L=10; h.block=m; h.nsec=high?2:1; h.flags=1|64|128;
    h.off_signs=allocate(out,d/8); h.off_mix=allocate(out,49*4);
    h.off_sec=allocate(out,64); h.off_scale=allocate(out,d*4);
    Floats x=transform(src,m,d,out,h);
    std::vector<double> energy(d);
    std::vector<unsigned> order(d);
    std::iota(order.begin(),order.end(),0);
    for(unsigned c=0;c<d;c++) for(unsigned r=0;r<m;r++) {
        double v=x[c*m+r]; energy[c]+=v*v;
    }
    // Upgrade the columns with the largest measured drop in squared error.
    const unsigned low=d-high;
    std::vector<std::array<Encoded,2>> fits(adaptive?d:0);
    if(adaptive) {
        #pragma omp parallel
        {
            std::vector<uint16_t> back(m*64);
            #pragma omp for
            for(unsigned c=0;c<d;++c) {
                float rms=energy[c]?float(std::sqrt(energy[c]/m)):1;
                for(unsigned n=0;n<h.nsec;++n) {
                    auto &fit=fits[c][n];
                    fit=fit_column(x.data()+c*m,m,first+n,rms,back);
#ifdef FAIRFORTH_REFINE
                    // Search a second path with the opposite normalized input.
                    // evaluate() fits a signed scale to the original x for either
                    // path. A tie preserves the original code and record layout.
                    auto alternate=fit_column(x.data()+c*m,m,first+n,-rms,back);
                    if(alternate.error < fit.error) fit=std::move(alternate);
#endif
                }
            }
        }
        auto benefit=[&](unsigned c){return fits[c][0].error-fits[c][1].error;};
        if(high) std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return benefit(a)<benefit(b);});
    } else {
        std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return energy[a]<energy[b];});
    }
    std::sort(order.begin(),order.begin()+low); std::sort(order.begin()+low,order.end());
    double sse=0;
    for(unsigned n=0;n<h.nsec;n++) {
        const unsigned cls=first+n,v=TVM10_V[cls],b=TVM10_B[cls],k=n?d-low:low;
        const auto *table=tables+TVM10_OFF[cls];
        RecSec s{cls,v,b,k,0,0,0,0};
        s.off_cols=allocate(out,4*k);
        s.off_path=allocate(out,m/(32*v)*k*b*4);
        s.off_seed=allocate(out,(k*(10-b)+7)/8);
        memcpy(out.data()+h.off_sec+n*sizeof(s),&s,sizeof(s));
        std::vector<uint16_t> seeds(k);
        #pragma omp parallel reduction(+:sse)
        {
            Floats col(m);
            std::vector<uint16_t> states(m/v),back(m/v*(1024>>b));
            #pragma omp for
            for(unsigned j=0;j<k;j++) {
                unsigned c=order[(n?low:0)+j];
                memcpy(out.data()+s.off_cols+4*j,&c,4);
                float scale;
                if(adaptive) {
                    states=std::move(fits[c][n].states);
                    scale=fits[c][n].scale;
                } else {
                    float rms=energy[c]?float(std::sqrt(energy[c]/m)):1;
                    for(unsigned r=0;r<m;r++) col[r]=x[c*m+r]/rms;
                    float gain=cls==3 ? trellis<4,6>(col.data(),m,table,states.data(),back)
                              :cls==4 ? trellis<2,4>(col.data(),m,table,states.data(),back)
                                      : trellis<2,5>(col.data(),m,table,states.data(),back);
                    scale=rms*gain;
                }
                memcpy(out.data()+h.off_scale+c*4,&scale,4);
                seeds[j]=states[0]>>b;
                for(unsigned p=0;p<m/(32*v);p++) {
                    uint32_t packet[6]={};
                    for(unsigned t=0;t<32;t++) {
                        unsigned state=states[32*p+t];
                        for(unsigned bit=0;bit<b;bit++) {
                            unsigned pos=t*b+bit;
                            packet[pos/32]|=((state>>(b-1-bit))&1u)<<(31-pos%32);
                        }
                        for(unsigned a=0;a<v;a++) {
                            double diff=table[state*v+a]*scale-x[c*m+(32*p+t)*v+a];
                            sse+=diff*diff;
                        }
                    }
                    memcpy(out.data()+s.off_path+(p*k+j)*b*4,packet,4*b);
                }
            }
        }
        for(unsigned j=0;j<k;j++) for(unsigned bit=0;bit<10-b;bit++) {
            unsigned pos=j*(10-b)+bit;
            out[s.off_seed+pos/8]|=((seeds[j]>>(9-b-bit))&1u)<<(7-pos%8);
        }
    }
    h.used=out.size(); memcpy(out.data(),&h,sizeof(h));
    if(const char *why=check_record(out.data(),out.size(),m,d,m,d,down)) throw std::runtime_error(why);
    const double total=std::accumulate(energy.begin(),energy.end(),0.);
    if(!std::isfinite(sse) || !(total>0)) throw std::runtime_error("invalid reconstruction");
    std::ofstream sink(argv[3],std::ios::binary);
    sink.write((const char*)out.data(),out.size()); sink.close();
    if(!sink) throw std::runtime_error("record write failed");
    std::cout<<argv[1]<<" bytes="<<out.size()<<" relative_frobenius_error="<<std::sqrt(sse/total)<<"\n";
} catch(const std::exception &e) {
    std::cerr<<e.what()<<"\n"; return 1;
}
