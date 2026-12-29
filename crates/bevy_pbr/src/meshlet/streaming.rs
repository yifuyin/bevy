use super::asset::{Meshlet, MeshletMesh};
use bevy_math::Vec2;
use core::ops::Range;

/// Independently uploadable geometry for a range of meshlets.
///
/// Meshlet IDs remain relative to the source asset's BVH. Geometry offsets within the
/// page are local to its buffers; the renderer must resolve the page before drawing.
pub struct MeshletGeometryPage {
    meshlets: Range<usize>,
    pub(super) positions: Vec<u32>,
    pub(super) normals: Vec<u32>,
    pub(super) uvs: Vec<Vec2>,
    pub(super) indices: Vec<u8>,
    pub(super) descriptors: Vec<Meshlet>,
}

impl MeshletGeometryPage {
    /// IDs of the meshlets in asset order.
    pub fn meshlets(&self) -> Range<usize> {
        self.meshlets.clone()
    }

    /// Packed position words.
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    /// Packed vertex normals.
    pub fn normals(&self) -> &[u32] {
        &self.normals
    }

    /// Vertex texture coordinates.
    pub fn uvs(&self) -> &[Vec2] {
        &self.uvs
    }

    /// Triangle indices padded to a four-byte GPU copy boundary.
    pub fn indices(&self) -> &[u8] {
        &self.indices
    }

    /// GPU descriptors in asset order, with offsets rebased to the page's buffers.
    pub fn descriptor_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.descriptors)
    }
}

impl MeshletMesh {
    /// Copies only the requested meshlets into an independently uploadable page.
    ///
    /// This works on the decoded meshlet asset. Page storage, eviction, and draw
    /// scheduling are handled separately from this preparation step.
    /// Returns `None` for an empty range, a range outside the asset, or invalid geometry.
    pub fn geometry_page(&self, meshlets: Range<usize>) -> Option<MeshletGeometryPage> {
        let source = self.meshlets.get(meshlets.clone())?;
        if source.is_empty() {
            return None;
        }

        let mut page = MeshletGeometryPage {
            meshlets,
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            descriptors: Vec::with_capacity(source.len()),
        };
        for original in source {
            let vertices = usize::from(original.vertex_count_minus_one) + 1;
            let position_stride = usize::from(original.bits_per_vertex_position_channel_x)
                + usize::from(original.bits_per_vertex_position_channel_y)
                + usize::from(original.bits_per_vertex_position_channel_z);
            let position_start = original.start_vertex_position_bit as usize;
            let start_word = position_start / 32;
            let end_word = position_start
                .checked_add(vertices * position_stride)?
                .div_ceil(32);
            let attribute_start = original.start_vertex_attribute_id as usize;
            let attributes = attribute_start..attribute_start.checked_add(vertices)?;
            let index_start = original.start_index_id as usize;
            let index_end = index_start.checked_add(3 * usize::from(original.triangle_count))?;

            // A source meshlet may begin partway through a word. Preserve its intra-word offset.
            let bit_offset = page.positions.len().checked_mul(32)? + position_start % 32;
            page.descriptors.push(Meshlet {
                start_vertex_position_bit: u32::try_from(bit_offset).ok()?,
                start_vertex_attribute_id: u32::try_from(page.normals.len()).ok()?,
                start_index_id: u32::try_from(page.indices.len()).ok()?,
                ..*original
            });
            page.positions
                .extend_from_slice(self.vertex_positions.get(start_word..end_word)?);
            page.normals
                .extend_from_slice(self.vertex_normals.get(attributes.clone())?);
            page.uvs.extend_from_slice(self.vertex_uvs.get(attributes)?);
            page.indices
                .extend_from_slice(self.indices.get(index_start..index_end)?);
        }
        page.indices
            .resize(page.indices.len().next_multiple_of(4), 0);
        Some(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn packs_reordered_clusters_without_copying_unrequested_geometry() {
        let meshlet = Meshlet {
            vertex_count_minus_one: 2,
            triangle_count: 1,
            bits_per_vertex_position_channel_x: 2,
            ..Meshlet::zeroed()
        };
        let mesh = MeshletMesh {
            meshlets: [
                Meshlet {
                    start_vertex_position_bit: 1,
                    start_index_id: 3,
                    ..meshlet
                },
                Meshlet {
                    start_vertex_position_bit: 31,
                    start_vertex_attribute_id: 3,
                    ..meshlet
                },
                Meshlet {
                    start_vertex_position_bit: 70,
                    start_vertex_attribute_id: 6,
                    start_index_id: 6,
                    ..meshlet
                },
            ]
            .into(),
            vertex_positions: [11, 22, 33].into(),
            vertex_normals: [0, 1, 2, 3, 4, 5, 6, 7, 8].into(),
            vertex_uvs: [Vec2::ZERO; 9].into(),
            indices: [2, 1, 0, 0, 1, 2, 1, 0, 2].into(),
            bvh: [].into(),
            meshlet_cull_data: [].into(),
            aabb: Default::default(),
            bvh_depth: 0,
        };

        let page = mesh.geometry_page(1..2).unwrap();
        assert_eq!(page.meshlets(), 1..2);
        assert_eq!(page.positions(), &[11, 22]);
        assert_eq!(page.normals(), &[3, 4, 5]);
        assert_eq!(page.uvs(), &[Vec2::ZERO; 3]);
        assert_eq!(page.indices(), &[2, 1, 0, 0]);
        assert_eq!(page.descriptors[0].start_vertex_position_bit, 31);
        assert_eq!(page.descriptors[0].start_vertex_attribute_id, 0);
        assert_eq!(page.descriptors[0].start_index_id, 0);
        assert_eq!(page.descriptor_bytes().len(), size_of::<Meshlet>());
        assert!(mesh.geometry_page(1..1).is_none());
        assert!(mesh.geometry_page(2..4).is_none());

        let both = mesh.geometry_page(1..3).unwrap();
        assert_eq!(both.positions(), &[11, 22, 33]);
        assert_eq!(both.indices(), &[2, 1, 0, 1, 0, 2, 0, 0]);
        assert_eq!(both.descriptors[1].start_vertex_position_bit, 70);
        assert_eq!(both.descriptors[1].start_vertex_attribute_id, 3);
        assert_eq!(both.descriptors[1].start_index_id, 3);
    }
}
