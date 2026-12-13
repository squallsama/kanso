use kanso_abi::OvkTexDesc;
use kanso_nvn::layout::{tex_calc_layout, tex_level_geom};
use kanso_nvn::swizzle::{swizzle_region_tegra, tegra_block_linear_off, LevelRegion};

#[test]
fn unaligned_writes_do_not_cross_gob_segments_or_slice_boundaries() {
    let d = OvkTexDesc { target: 2, width: 141, height: 13, depth: 3, levels: 1, format: 1, ..OvkTexDesc::default() };
    let geom = tex_level_geom(&d, 0);
    let region = LevelRegion { x: 11, y: 6, z: 1, bytes: 123, rows: 5, slices: 2 };
    assert_eq!(region.linear_len(122, 660), None);
    assert_eq!(region.linear_len(128, 639), None);
    let n = region.linear_len(128, 660).unwrap();
    let src: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    let mut actual = vec![0xff; tex_calc_layout(&d).size];
    let mut expected = actual.clone();
    for z in 0..2 {
        for y in 0..5 {
            for x in 0..123 {
                let at = tegra_block_linear_off(&geom, 11 + x, 6 + y, 1 + z).unwrap();
                expected[at] = src[(z * 660 + y * 128 + x) as usize];
            }
        }
    }
    assert!(swizzle_region_tegra(&geom, &region, &src, 128, 660, &mut actual));
    assert_eq!(actual, expected);
}
