#pragma once

#include "physics/physics.hpp"
#include <filesystem>
#include <cstring>
#include <type_traits>
#ifdef _WIN32
#include <windows.h>
#endif

namespace aether {

static_assert(sizeof(TriBVHNode) == 32);
struct BvhCacheHeader {
    char magic[8]; // "AETHBVH1"
    u64 keyHash;
    u32 nTris;
    u32 nodeCount;
    bool valid(u64 key, u32 triangles) const {
        return std::memcmp(magic,"AETHBVH1",8)==0 && keyHash==key && nTris==triangles &&
            nodeCount>0 && nodeCount<=2ull*nTris+4;
    }
};

// Keep the existing disk format and tree order. A resident mapping costs only
// the pages touched by the path. Readers retain the view even if a new cache
// replaces the file. Any open, mapping or length failure uses the old loader.
inline std::shared_ptr<StaticMeshBVH> mapCollisionTree(
    const std::filesystem::path& file, u64 key, u32 triangles)
{
#ifdef _WIN32
    static_assert(std::is_trivially_copyable_v<TriBVHNode>);
    static_assert(sizeof(BvhCacheHeader)%alignof(TriBVHNode)==0);
    HANDLE f=CreateFileW(file.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if (f==INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER bytes{};
    HANDLE mapping=nullptr;
    if (GetFileSizeEx(f,&bytes) && bytes.QuadPart>=static_cast<LONGLONG>(sizeof(BvhCacheHeader))) {
        mapping=CreateFileMappingW(f,nullptr,PAGE_READONLY,0,0,nullptr);
    }
    CloseHandle(f);
    if (!mapping) return {};
    const auto* base=static_cast<const unsigned char*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
    CloseHandle(mapping);
    if (!base) return {};
    std::shared_ptr<const void> lease(base,[](const void* view){ UnmapViewOfFile(view); });
    BvhCacheHeader h{};
    std::memcpy(&h,base,sizeof h);
    if (!h.valid(key,triangles)) return {};
    const auto nodeBytes=static_cast<u64>(h.nodeCount)*sizeof(TriBVHNode);
    if (sizeof(h)+nodeBytes+static_cast<u64>(triangles)*sizeof(u32)!=static_cast<u64>(bytes.QuadPart))
        return {};
    auto tree=std::make_shared<StaticMeshBVH>();
    tree->mapping=std::move(lease);
    tree->mappedNodes={reinterpret_cast<const TriBVHNode*>(base+sizeof h),h.nodeCount};
    tree->mappedIndices={reinterpret_cast<const u32*>(base+sizeof h+nodeBytes),triangles};
    tree->built=true;
    return tree;
#else
    return {};
#endif
}

} // namespace aether
