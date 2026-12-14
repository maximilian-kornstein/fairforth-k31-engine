// Apple only. Run the same packet unpacker through the Metal runtime compiler.
static void compare_metal(const uint32_t * words, size_t bytes, const unsigned (&args)[7],
                          unsigned count, const std::vector<uint16_t> & expected) {
    @autoreleasepool {
        static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("No Metal device available");
        static id<MTLCommandQueue> queue = [device newCommandQueue];
        static id<MTLComputePipelineState> pipeline = nil;
        if (!pipeline) {
            NSError * error = nil;
            NSString * source = [NSString stringWithContentsOfFile:@"tests/mac/decode.metal"
                                                          encoding:NSUTF8StringEncoding error:&error];
            if (!source) throw std::runtime_error(error.localizedDescription.UTF8String);
            id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
            if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
            id<MTLFunction> fn = [library newFunctionWithName:@"unpack"];
            if (!fn) throw std::runtime_error("Missing unpack kernel");
            pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
            std::cout << device.name.UTF8String << ", recommended working set "
                      << device.recommendedMaxWorkingSetSize / 1073741824.0 << " GiB\n";
        }
        const size_t n = expected.size() * sizeof(uint16_t);
        id<MTLBuffer> record = [device newBufferWithBytes:words length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> tables = [device newBufferWithBytes:tvm10_table_half length:sizeof(tvm10_table_half)
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!record || !tables || !output || !enc) throw std::runtime_error("Metal allocation failed");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:record offset:0 atIndex:0];
        [enc setBuffer:tables offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal dispatch failed");
        if (memcmp(output.contents, expected.data(), n)) throw std::runtime_error("Metal unpack mismatch");
    }
}
