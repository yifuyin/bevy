use crate::meshlet::asset::{BvhNode, MeshletCullData};

use super::{asset::Meshlet, persistent_buffer::PersistentGpuBufferable};
use alloc::sync::Arc;
use bevy_math::Vec2;
use bevy_render::render_resource::{BufferAddress, COPY_BUFFER_ALIGNMENT};
use wgpu_types::WriteOnly;

impl PersistentGpuBufferable for Arc<[BvhNode]> {
    type Metadata = u32;

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<BvhNode>()
    }

    fn write_bytes_le(
        &self,
        base_meshlet_index: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        buffer_offset: BufferAddress,
    ) {
        const SIZE: usize = size_of::<BvhNode>();
        for (i, &node) in self.iter().enumerate() {
            let bytes: [u8; SIZE] =
                bytemuck::cast(node.offset_aabbs(base_meshlet_index, buffer_offset));
            buffer_slice
                .slice(i * SIZE..(i + 1) * SIZE)
                .copy_from_slice(&bytes);
        }
    }
}

impl BvhNode {
    fn offset_aabbs(mut self, base_meshlet_index: u32, buffer_offset: BufferAddress) -> Self {
        let size = size_of::<BvhNode>();
        let base_bvh_node_index = (buffer_offset / size as u64) as u32;
        for i in 0..self.aabbs.len() {
            self.aabbs[i].child_offset += if self.child_is_bvh_node(i) {
                base_bvh_node_index
            } else {
                base_meshlet_index
            };
        }
        self
    }

    fn child_is_bvh_node(&self, i: usize) -> bool {
        self.child_counts[i] == u8::MAX
    }
}

impl PersistentGpuBufferable for Arc<[Meshlet]> {
    type Metadata = (u64, u64, u64);

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<Meshlet>()
    }

    fn write_bytes_le(
        &self,
        (vertex_position_offset, vertex_attribute_offset, index_offset): Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        let vertex_position_offset = (vertex_position_offset * 8) as u32;
        let vertex_attribute_offset = (vertex_attribute_offset as usize / size_of::<u32>()) as u32;
        let index_offset = index_offset as u32;

        for (i, meshlet) in self.iter().enumerate() {
            let size = size_of::<Meshlet>();
            let i = i * size;
            let bytes = bytemuck::cast::<_, [u8; size_of::<Meshlet>()]>(Meshlet {
                start_vertex_position_bit: meshlet.start_vertex_position_bit
                    + vertex_position_offset,
                start_vertex_attribute_id: meshlet.start_vertex_attribute_id
                    + vertex_attribute_offset,
                start_index_id: meshlet.start_index_id + index_offset,
                ..*meshlet
            });
            buffer_slice.slice(i..(i + size)).copy_from_slice(&bytes);
        }
    }
}

impl PersistentGpuBufferable for Arc<[MeshletCullData]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<MeshletCullData>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        offset: BufferAddress,
    ) {
        const SIZE: usize = size_of::<MeshletCullData>();
        let base = (offset / SIZE as u64) as u32;
        for (i, mut data) in self.iter().copied().enumerate() {
            if data.aabb.child_offset != 0 {
                data.aabb.child_offset += base;
            }
            buffer_slice
                .slice(i * SIZE..(i + 1) * SIZE)
                .copy_from_slice(bytemuck::bytes_of(&data));
        }
    }
}

impl PersistentGpuBufferable for Arc<[u8]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len().next_multiple_of(COPY_BUFFER_ALIGNMENT as usize)
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        // Triangle indices are packed three bytes at a time. Pad the GPU copy,
        // leaving the meshlet's index offsets and triangle counts unchanged.
        let len = self.len();
        let padded_len = self.size_in_bytes();
        buffer_slice.slice(..len).copy_from_slice(self);
        if padded_len > len {
            let zeros = [0; COPY_BUFFER_ALIGNMENT as usize];
            buffer_slice
                .slice(len..padded_len)
                .copy_from_slice(&zeros[..padded_len - len]);
        }
    }
}

impl PersistentGpuBufferable for Arc<[u32]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<u32>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(bytemuck::cast_slice(self));
    }
}

impl PersistentGpuBufferable for Arc<[Vec2]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<Vec2>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(bytemuck::cast_slice(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_triangle_indices_into_aligned_gpu_writes() {
        for indices in [
            vec![2, 1, 0],
            vec![0, 1, 2, 0, 2, 3],
            vec![0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 2, 3],
        ] {
            let indices: Arc<[u8]> = indices.into();
            let mut buffer = vec![255; indices.size_in_bytes()];
            indices.write_bytes_le((), WriteOnly::from(buffer.as_mut_slice()), 0);
            assert!(buffer.len().is_multiple_of(COPY_BUFFER_ALIGNMENT as usize));
            assert_eq!(&buffer[..indices.len()], indices.as_ref());
            assert!(buffer[indices.len()..].iter().all(|&byte| byte == 0));
        }
    }
}
