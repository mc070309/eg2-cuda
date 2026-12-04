#include "eg2/runtime/stream_pool.hpp"

namespace eg2 {

StreamPool::StreamPool() {
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_h2d_, cudaStreamNonBlocking));
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&text_,     cudaStreamNonBlocking));
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&vision_,   cudaStreamNonBlocking));
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&audio_,    cudaStreamNonBlocking));
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&backbone_, cudaStreamNonBlocking));
}

StreamPool::~StreamPool() {
    if (copy_h2d_) cudaStreamDestroy(copy_h2d_);
    if (text_)     cudaStreamDestroy(text_);
    if (vision_)   cudaStreamDestroy(vision_);
    if (audio_)    cudaStreamDestroy(audio_);
    if (backbone_) cudaStreamDestroy(backbone_);
}

void StreamPool::sync_all() const {
    EG2_CUDA_CHECK(cudaStreamSynchronize(copy_h2d_));
    EG2_CUDA_CHECK(cudaStreamSynchronize(text_));
    EG2_CUDA_CHECK(cudaStreamSynchronize(vision_));
    EG2_CUDA_CHECK(cudaStreamSynchronize(audio_));
    EG2_CUDA_CHECK(cudaStreamSynchronize(backbone_));
}

} // namespace eg2
