use std::path::{Path, PathBuf};

use image::{DynamicImage, GenericImageView, Pixel, Rgb, RgbImage};
use rawloader::CFA;
use threadpool::ThreadPool;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 3 {
        eprintln!("Usage: {} <input_dir> <output_dir>", args[0]);
        std::process::exit(1);
    }

    let input_dir = Path::new(&args[1]);
    let output_dir = Path::new(&args[2]);

    let mut images = Vec::with_capacity(1024);

    let dir = walkdir::WalkDir::new(input_dir);
    for dir in dir.into_iter().flatten() {
        let Some(ext) = dir.path().extension() else {
            continue;
        };

        let ty = match ext.to_string_lossy().to_uppercase().as_ref() {
            "CR2" => ImageType::CR2,
            "JPG" | "jpg" | "JPEG" | "jpeg" => continue,
            "MP4" | "MOV" | "THM" | "pp3" | "xmp" | "zip" | "db" => continue,
            ext => panic!("{ext}"),
        };

        images.push(UnloadedImg {
            path: dir.into_path(),
            ty,
        });
    }

    std::fs::create_dir_all(output_dir).unwrap();

    let pool = ThreadPool::default();

    for img in images {
        let output_dir = output_dir.to_path_buf();
        pool.execute(move || {
            convert_img(&img, &output_dir);
        })
    }

    pool.join();
}

fn convert_img(img: &UnloadedImg, root: &Path) {
    let raw = rawloader::decode_file(&img.path).unwrap_or_else(|err| {
        panic!("failed for {:?}: {err}", img.path);
    });

    match raw.cpp {
        1 => {}
        3 => {}
        cpp => unimplemented!("unknown format with {cpp} cpp"),
    };

    let cam_to_xyz = raw.cam_to_xyz_normalized();
    let [red_wb, green_wb, blue_wb, _] = raw.neutralwb();
    if let rawloader::RawImageData::Integer(data) = raw.data {
        // use green as reference point
        let [red_wb, green_wb, blue_wb, _] = raw.wb_coeffs;
        let normalized_wb_coeffs = [red_wb / green_wb, 1., blue_wb / green_wb];

        let new_img = bayer_demosaic(
            data,
            raw.width,
            raw.height,
            raw.cfa,
            raw.blacklevels,
            raw.whitelevels,
            normalized_wb_coeffs,
            raw.crops,
            [raw.xyz_to_cam[0], raw.xyz_to_cam[1], raw.xyz_to_cam[2]],
            cam_to_xyz,
        );

        let path = root
            .join(img.path.file_stem().unwrap())
            .with_extension("jpg");
        new_img.save(&path).unwrap();
        dbg!(path);
    }
}

#[derive(Debug)]
enum ImageType {
    CR2,
    Jpeg,
}

#[derive(Debug)]
struct UnloadedImg {
    path: PathBuf,
    ty: ImageType,
}

const SRGB_GAMMA_CORRECTION: f32 = 2.2;

const SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

const XYZ_TO_SRGB: [[f32; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

fn bayer_demosaic(
    elements: Vec<u16>,
    width: usize,
    height: usize,
    cfa: CFA,
    blacklevels: [u16; 4],
    whitelevels: [u16; 4],
    whitebalance: [f32; 3],
    crops: [usize; 4],
    xyz2cam: [[f32; 3]; 3],
    cam2xyz: [[f32; 4]; 3],
) -> RgbImage {
    let DynamicImage::ImageRgb32F(mut img) =
        DynamicImage::new_rgb32f((width / cfa.width) as u32, (height / cfa.height) as u32)
    else {
        unreachable!();
    };

    let [r_blacklevel, g_blacklevel, b_blacklevel, _] = blacklevels;
    let [r_whitelevel, g_whitelevel, b_whitelevel, _] = whitelevels;
    let [r_whitebalance, g_whitebalance, b_whitebalance] = whitebalance;

    let r_linear_range = (r_whitelevel - r_blacklevel) as f32;
    let g_linear_range = (g_whitelevel - g_blacklevel) as f32;
    let b_linear_range = (b_whitelevel - b_blacklevel) as f32;

    let xyz2cam = nalgebra::Matrix3::from_row_iterator(xyz2cam.into_iter().flatten());
    let srgb2xyz = nalgebra::Matrix3::from_row_iterator(SRGB_TO_XYZ.into_iter().flatten());

    let mut srgb2cam = xyz2cam * srgb2xyz;

    fn normalize_rows(matrix: &mut nalgebra::Matrix3<f32>) {
        for mut row in matrix.row_iter_mut() {
            let row_sum: f32 = row.iter().sum();
            if row_sum != 0.0 {
                row.apply(|x| *x /= row_sum);
            }
        }
    }

    // let srgb2cam = srgb2cam.normalize();
    normalize_rows(&mut srgb2cam);
    let cam2srgb = srgb2cam.try_inverse().unwrap();

    // let xyz2srgb = nalgebra::Matrix3::from_iterator(XYZ_TO_SRGB.into_iter().flatten());
    // let cam2xyz =
    //     nalgebra::Matrix3::from_iterator(cam2xyz.iter().flat_map(|v| v[..3].iter().copied()));

    // dbg!(xyz2srgb);
    // dbg!(cam2xyz);

    // let mut cam2srgb = cam2xyz * xyz2srgb;
    // normalize_rows(&mut cam2srgb);
    // dbg!(cam2srgb);
    // let xyz = cam2rgb.try

    for row in (0..height).step_by(cfa.height) {
        for ele in (0..width).step_by(cfa.width) {
            // let CfaKernel { r, g1, g2, b } = RGGB;

            let red = elements[(row * width) + ele].saturating_sub(r_blacklevel) as f32;
            let green_1 = elements[(row * width) + ele + 1].saturating_sub(g_blacklevel) as f32;
            let green_2 = elements[((row + 1) * width) + ele].saturating_sub(g_blacklevel) as f32;
            let blue = elements[((row + 1) * width) + ele + 1].saturating_sub(b_blacklevel) as f32;

            let green_1 = green_1 / g_linear_range;
            let green_2 = green_2 / g_linear_range;

            let red = red / r_linear_range;
            let green = (green_1 + green_2) / 2.;
            let blue = blue / b_linear_range;

            let red = red * r_whitebalance;
            let green = green * g_whitebalance;
            let blue = blue * b_whitebalance;

            let red =
                red * cam2srgb.row(0)[0] + green * cam2srgb.row(0)[1] + blue * cam2srgb.row(0)[2];
            let green =
                red * cam2srgb.row(1)[0] + green * cam2srgb.row(1)[1] + blue * cam2srgb.row(1)[2];
            let blue =
                red * cam2srgb.row(2)[0] + green * cam2srgb.row(2)[1] + blue * cam2srgb.row(2)[2];

            let red = red.min(1.).max(0.) * 1.694671512183562;
            let green = green.min(1.).max(0.) * 1.694671512183562;
            let blue = blue.min(1.).max(0.) * 1.694671512183562;

            let red = red.min(1.).max(0.).powf(1. / SRGB_GAMMA_CORRECTION);
            let green = green.min(1.).max(0.).powf(1. / SRGB_GAMMA_CORRECTION);
            let blue = blue.min(1.).max(0.).powf(1. / SRGB_GAMMA_CORRECTION);

            let pix = Rgb([red, green, blue]);

            let row = row / 2;
            let col = ele / 2;

            img.put_pixel(col as u32, row as u32, pix);
        }
    }

    let grayscale = DynamicImage::ImageRgb32F(img.clone()).grayscale();
    let vec: Vec<_> = grayscale
        .pixels()
        .map(|p| p.2.to_luma().0[0] as f64 / u8::MAX as f64)
        .collect();
    let len = vec.len();
    let sum: f64 = vec.into_iter().sum();
    let mean = sum / len as f64;
    let grayscale = 0.25 / mean;
    dbg!(grayscale);

    let mut img = DynamicImage::ImageRgb32F(img).to_rgb8();

    let [top, right, bottom, left] = crops;
    let (width, height) = img.dimensions();
    let img = image::imageops::crop(
        &mut img,
        left as u32,
        top as u32,
        width - right as u32,
        height - bottom as u32,
    )
    .to_image();

    img
}

fn nn_interpolation() {}

enum BayerCfaOrder {
    GRBG,
    GBRG,
    RGGB,
    BGGR,
}

impl BayerCfaOrder {
    #[inline(always)]
    fn red_offset(&self) -> (usize, usize) {
        match self {
            //                      x, y
            BayerCfaOrder::GRBG => (1, 0),
            BayerCfaOrder::GBRG => (0, 1),
            BayerCfaOrder::RGGB => (0, 0),
            BayerCfaOrder::BGGR => (1, 1),
        }
    }

    #[inline(always)]
    fn blue_offset(&self) -> (usize, usize) {
        match self {
            //                      x, y
            BayerCfaOrder::GRBG => (0, 1),
            BayerCfaOrder::GBRG => (1, 0),
            BayerCfaOrder::RGGB => (1, 1),
            BayerCfaOrder::BGGR => (0, 0),
        }
    }
}

struct CfaKernel {
    r: (usize, usize),
    g1: (usize, usize),
    g2: (usize, usize),
    b: (usize, usize),
}

const fn to_xy(n: usize) -> (usize, usize) {
    assert!(n < 4);
    (n % 2, n / 2)
}

macro_rules! kernel {
    ($name:ident [$c1:ident, $c2:ident, $c3:ident, $c4:ident]) => {
        const $name: CfaKernel = CfaKernel {
            $c1: to_xy(0),
            $c2: to_xy(1),
            $c3: to_xy(2),
            $c4: to_xy(3),
        };
    };
}

kernel!(GRBG [g1, r, b, g2]);
kernel!(GBRG [g1, b, r, g2]);
kernel!(RGGB [r, g1, g2, b]);
kernel!(BGGR [b, g1, g2, r]);
