// Single-device activity tracing only, compiled with the installed CUDA 13 CUPTI headers.
#include <cupti.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <atomic>
static FILE* dest=nullptr;
static std::atomic<uint64_t> dropped{0};
static std::atomic<int> errors{0};
static uint64_t CUPTIAPI realtime(){
    timespec t{}; clock_gettime(CLOCK_REALTIME,&t);
    return static_cast<uint64_t>(t.tv_sec)*1000000000ull+t.tv_nsec;
}
static void CUPTIAPI request(uint8_t** p,size_t* size,size_t* maxrecords){
    *maxrecords=0; *size=16*1024*1024;
    if(posix_memalign((void**)p,64,*size)) std::abort();
}
static void CUPTIAPI complete(CUcontext ctx, uint32_t stream,uint8_t* buf,size_t size,size_t valid){
    CUpti_Activity* rec=nullptr;
    CUptiResult rc;
    while ((rc=cuptiActivityGetNextRecord(buf,valid,&rec))==CUPTI_SUCCESS) {
        if(rec->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind==CUPTI_ACTIVITY_KIND_KERNEL){
            auto* k=(CUpti_ActivityKernel10*)rec;
            fprintf(dest,"kernel\t%llu\t%llu\t%u\t%u\t0\t0\t%s\n",
                (unsigned long long)k->start,(unsigned long long)k->end,
                k->deviceId,k->streamId,k->name ? k->name : "");
        }
        if(rec->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
            auto* c=(CUpti_ActivityMemcpy6*)rec;
            fprintf(dest,"copy\t%llu\t%llu\t%u\t%u\t%llu\t%llu\t%d\n",
                (unsigned long long)c->start,(unsigned long long)c->end,
                c->deviceId,c->streamId,(unsigned long long)c->bytes,
                (unsigned long long)c->copyCount,(int)c->copyKind);
        }
    }
    if(rc!=CUPTI_ERROR_MAX_LIMIT_REACHED) ++errors;
    size_t n=0;
    if(cuptiActivityGetNumDroppedRecords(ctx,stream,&n)==CUPTI_SUCCESS) dropped+=n;
    else ++errors;
    free(buf);
}
#define ENSURE(expr) do { CUptiResult r=(expr); if(r!=CUPTI_SUCCESS){const char* s=nullptr;cuptiGetResultString(r,&s);fprintf(stderr,"%s: %s\n",#expr,s?s:"error");return (int)r;} }while(0)
extern "C" int begin_trace(const char* path){
    dest=fopen(path,"wx"); if(!dest) return -1;
    ENSURE(cuptiActivityRegisterTimestampCallback(realtime));
    ENSURE(cuptiActivityRegisterCallbacks(request,complete));
    ENSURE(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    ENSURE(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    return 0;
}
extern "C" int end_trace(){
    ENSURE(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    ENSURE(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    ENSURE(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ENSURE(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    fflush(dest);
    return (dropped.load() || errors.load())?-2:0;
}
