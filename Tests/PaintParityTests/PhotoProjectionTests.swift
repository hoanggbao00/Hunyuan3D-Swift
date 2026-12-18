import XCTest
import ImageIO
@testable import HunyuanPaintMLX

/// Photo projection on a box: each side must take the colour of the photo shot from its camera.
final class PhotoProjectionTests: XCTestCase {
    /// Unit box, outward CCW winding (Y up, front +Z as in shape meshes).
    private func box() -> LoadedMesh {
        let v: [Float] = [-1, -1,  1,   1, -1,  1,   1,  1,  1,  -1,  1,  1,     // front z+
                          -1, -1, -1,   1, -1, -1,   1,  1, -1,  -1,  1, -1]     // back z-
        let f: [UInt32] = [0, 1, 2, 0, 2, 3,   5, 4, 7, 5, 7, 6,               // front, back
                           4, 0, 3, 4, 3, 7,   1, 5, 6, 1, 6, 2,               // -x, +x
                           3, 2, 6, 3, 6, 7,   4, 5, 1, 4, 1, 0]               // top, bottom
        return LoadedMesh(vertices: v.map { $0 * 0.5 }, faces: f)
    }

    private func solid(_ rgb: (UInt8, UInt8, UInt8), azim: Float, size: Int = 64) -> PhotoView {
        var px = [UInt8](repeating: 0, count: size * size * 4)
        for i in 0..<(size * size) { px[i*4] = rgb.0; px[i*4+1] = rgb.1; px[i*4+2] = rgb.2; px[i*4+3] = 255 }
        return PhotoView(azim: azim, width: size, height: size, rgba: px)
    }

    /// Centre pixel of each of the four preview tiles (front, 90, back, 270).
    private func tileCentres(_ png: Data, res: Int) throws -> [(Int, Int, Int)] {
        let src = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let w = img.width, h = img.height
        var px = [UInt8](repeating: 0, count: w * h * 4)
        px.withUnsafeMutableBytes { buf in
            let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return (0..<4).map { t in
            let o = ((h / 2) * w + t * res + res / 2) * 4
            return (Int(px[o]), Int(px[o + 1]), Int(px[o + 2]))
        }
    }

    func testEachSideTakesItsOwnPhoto() throws {
        let colours: [(Float, (UInt8, UInt8, UInt8))] = [(0, (230, 20, 20)), (90, (20, 200, 20)),
                                                         (180, (20, 20, 230)), (270, (230, 200, 20))]
        let views = colours.map { solid($0.1, azim: $0.0) }
        let r = try XCTUnwrap(PhotoProjection.paint(mesh: box(), views: views, tex: 256, res: 128, previewRes: 64))
        for f in r.fits { XCTAssertGreaterThan(f.iou, 0.9, "\(f)") }
        XCTAssertGreaterThan(r.coverage, 0.6, "top and bottom are hidden, the four sides are seen")
        let got = try tileCentres(try XCTUnwrap(r.previewPNG), res: 64)
        for (c, want) in zip(got, colours.map(\.1)) {
            XCTAssertEqual(c.0, Int(want.0), accuracy: 25, "\(got)")
            XCTAssertEqual(c.1, Int(want.1), accuracy: 25, "\(got)")
            XCTAssertEqual(c.2, Int(want.2), accuracy: 25, "\(got)")
        }
    }

    func testFitFindsAPhotoThatIsSmallerAndOffCentre() {
        let R = MeshRender(); R.loadMesh(box().vertices, box().faces)
        let res = 128
        let sil = R.silhouette(0, 0, res)
        // Object occupies a 30x30 square at (10, 20) of a 64x64 transparent photo.
        var px = [UInt8](repeating: 0, count: 64 * 64 * 4)
        for y in 20..<50 { for x in 10..<40 { px[(y * 64 + x) * 4 + 3] = 255 } }
        let fit = PhotoProjection.fitPhoto(PhotoView(azim: 0, width: 64, height: 64, rgba: px),
                                           silhouette: sil, res: res)
        XCTAssertGreaterThan(fit.iou, 0.9, "\(fit)")
        XCTAssertFalse(fit.flipped)
    }
}
