import Foundation
import CoreGraphics
import ImageIO
import MLX

/// One reference photo with a known camera azimuth (paint camera convention: 0 = front,
/// 180 = back). RGBA8, straight (not premultiplied) alpha; alpha < 128 is background.
public struct PhotoView {
    public let azim: Float
    public let width: Int, height: Int
    public let rgba: [UInt8]
    public var mirror: Bool

    public init(azim: Float, width: Int, height: Int, rgba: [UInt8], mirror: Bool = false) {
        self.azim = azim; self.width = width; self.height = height; self.rgba = rgba; self.mirror = mirror
    }

    /// Decode a PNG/JPEG into straight-alpha RGBA8.
    public static func load(_ url: URL, azim: Float, mirror: Bool = false) -> PhotoView? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        let w = img.width, h = img.height
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let ok = px.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        for i in stride(from: 0, to: px.count, by: 4) where px[i + 3] > 0 && px[i + 3] < 255 {
            let a = Float(px[i + 3]) / 255
            for k in 0..<3 { px[i + k] = UInt8(min(255, Float(px[i + k]) / a + 0.5)) }
        }
        return PhotoView(azim: azim, width: w, height: h, rgba: px, mirror: mirror)
    }

    func alpha(_ x: Int, _ y: Int) -> UInt8 {
        let xx = mirror ? width - 1 - x : x
        return rgba[(y * width + xx) * 4 + 3]
    }
}

/// How well a photo lines up with the mesh silhouette from its camera.
public struct PhotoFit: CustomStringConvertible {
    public let azim: Float
    public let mirror: Bool
    public let flipped: Bool
    public let iou: Float
    let scale: Float, dy: Float, dx: Float          // grid px -> photo px mapping
    let silY: Float, silX: Float                     // silhouette bbox centre (grid px)

    public var description: String {
        String(format: "azim %3.0f%@%@  IoU %.3f", azim, mirror ? " mirror" : "", flipped ? " vflip" : "", iou)
    }
}

/// Texture a mesh straight from reference photos, with no diffusion model: each texel takes its
/// color from the photos that see it most head-on (`MeshRender.bakeMulti`, visibility tested),
/// and texels no photo sees are filled from their neighbours (`MeshRender.inpaint`).
/// Each photo is fitted onto the mesh silhouette from its camera (scale + shift search on IoU).
public enum PhotoProjection {
    public struct Result {
        public let paint: PaintResult
        public let fits: [PhotoFit]
        public let coverage: Float                   // share of used texels some photo sees
        public let previewPNG: Data?                 // front, left, back, right renders side by side
    }

    public static func paint(mesh: LoadedMesh, views: [PhotoView], tex: Int = 2048, res: Int = 1024,
                             previewRes: Int = 0,
                             onProgress: ((String, Float) -> Void)? = nil,
                             isCancelled: () -> Bool = { false }) -> Result? {
        guard !views.isEmpty else { return nil }
        onProgress?("Unwrapping UVs", 0.05)
        guard let uw = xatlasUnwrap(vertices: mesh.vertices, vertexCount: mesh.vertexCount,
                                    faces: mesh.faces, faceCount: mesh.faceCount) else { return nil }
        var V = [Float](repeating: 0, count: uw.vertexCount * 3)
        for i in 0..<uw.vertexCount {
            let o = Int(uw.vmapping[i]) * 3
            V[i*3] = mesh.vertices[o]; V[i*3+1] = mesh.vertices[o+1]; V[i*3+2] = mesh.vertices[o+2]
        }
        let R = MeshRender(); R.loadMesh(V, uw.indices); R.setUV(uw.uvs, flipV: true)
        if isCancelled() { return nil }

        onProgress?("Fitting photos", 0.3)
        var images: [MLXArray] = [], fits: [PhotoFit] = []
        for v in views {
            if isCancelled() { return nil }
            let sil = R.silhouette(0, v.azim, res)
            let fit = fitPhoto(v, silhouette: sil, res: res)
            fits.append(fit)
            images.append(MLXArray(alignedImage(v, fit: fit, res: res), [res, res, 3]))
        }
        if isCancelled() { return nil }

        onProgress?("Baking texture", 0.6)
        let elevs = [Float](repeating: 0, count: views.count)
        let (texs, covered) = R.bakeMulti([images], elevs, views.map(\.azim), textureSize: tex)
        let (_, _, used) = R.uvRasterize(tex)
        let usedN = used.asType(.int32).sum().item(Int.self)
        let covN = (covered .&& used).asType(.int32).sum().item(Int.self)
        if isCancelled() { return nil }

        onProgress?("Filling hidden areas", 0.85)
        let texC = MeshRender.inpaint(texs[0], covered); eval(texC)
        guard let png = pngData(texC) else { return nil }
        var preview: Data? = nil
        if previewRes > 0 {
            let shots = [Float(0), 90, 180, 270].map { R.renderTextured(0, $0, previewRes, texC) }
            preview = pngData(concatenated(shots, axis: 1))
        }
        var uvOut = uw.uvs
        for i in 0..<(uvOut.count / 2) { uvOut[i*2+1] = 1 - uvOut[i*2+1] }   // viewer top-left
        onProgress?("Done", 1.0)
        return Result(paint: PaintResult(vertices: V, faces: uw.indices, uvs: uvOut, albedoPNG: png),
                      fits: fits, coverage: usedN > 0 ? Float(covN) / Float(usedN) : 0,
                      previewPNG: preview)
    }

    /// IoU of the photo against the silhouette of every camera / mirror choice, best first.
    /// A diagnostic for the camera convention; the app passes fixed azimuths.
    public static func probe(mesh: LoadedMesh, view: PhotoView, res: Int = 256) -> [PhotoFit] {
        let R = MeshRender(); R.loadMesh(mesh.vertices, mesh.faces)
        var out: [PhotoFit] = []
        for az: Float in [0, 90, 180, 270] {
            let sil = R.silhouette(0, az, res)
            for m in [false, true] {
                let v = PhotoView(azim: az, width: view.width, height: view.height, rgba: view.rgba, mirror: m)
                out.append(fitPhoto(v, silhouette: sil, res: res))
            }
        }
        return out.sorted { $0.iou > $1.iou }
    }

    // MARK: - fitting

    static func bbox(_ w: Int, _ h: Int, _ inside: (Int, Int) -> Bool) -> (r0: Int, r1: Int, c0: Int, c1: Int)? {
        var r0 = h, r1 = -1, c0 = w, c1 = -1
        for r in 0..<h { for c in 0..<w where inside(c, r) {
            r0 = min(r0, r); r1 = max(r1, r); c0 = min(c0, c); c1 = max(c1, c)
        } }
        return r1 < 0 ? nil : (r0, r1, c0, c1)
    }

    /// Fit by matching bounding-box height and centre, then refine scale and shift on IoU
    /// at a coarse grid. Tries both vertical orientations of the grid.
    static func fitPhoto(_ v: PhotoView, silhouette sil: [Bool], res: Int) -> PhotoFit {
        guard let sb = bbox(res, res, { sil[$1 * res + $0] }),
              let pb = bbox(v.width, v.height, { v.alpha($0, $1) >= 128 }) else {
            return PhotoFit(azim: v.azim, mirror: v.mirror, flipped: false, iou: 0, scale: 1, dy: 0, dx: 0,
                            silY: Float(res) / 2, silX: Float(res) / 2)
        }
        // coarse silhouette for scoring
        let cr = min(res, 192), step = Float(res) / Float(cr)
        var coarse = [Bool](repeating: false, count: cr * cr)
        for r in 0..<cr { for c in 0..<cr { coarse[r * cr + c] = sil[Int(Float(r) * step) * res + Int(Float(c) * step)] } }
        let s0 = Float(sb.r1 - sb.r0 + 1) / Float(pb.r1 - pb.r0 + 1)
        let scy = Float(sb.r0 + sb.r1) / 2, scx = Float(sb.c0 + sb.c1) / 2
        let pcy = Float(pb.r0 + pb.r1) / 2, pcx = Float(pb.c0 + pb.c1) / 2

        func score(_ s: Float, _ dy: Float, _ dx: Float, _ flip: Bool) -> Float {
            var inter = 0, uni = 0
            for r in 0..<cr {
                let gr = Float(r) * step
                let rr = flip ? Float(res - 1) - gr : gr
                let py = Int(pcy + (rr - scy - dy) / s)
                for c in 0..<cr {
                    let gc = Float(c) * step
                    let px = Int(pcx + (gc - scx - dx) / s)
                    let a = py >= 0 && py < v.height && px >= 0 && px < v.width && v.alpha(px, py) >= 128
                    let b = coarse[r * cr + c]
                    if a && b { inter += 1 }
                    if a || b { uni += 1 }
                }
            }
            return uni > 0 ? Float(inter) / Float(uni) : 0
        }
        var best = (iou: Float(-1), s: s0, dy: Float(0), dx: Float(0), flip: false)
        for flip in [false, true] {
            let i = score(s0, 0, 0, flip)
            if i > best.iou { best = (i, s0, 0, 0, flip) }
        }
        let span = Float(sb.r1 - sb.r0 + 1)
        for _ in 0..<2 {                                         // two refinement rounds
            let base = best
            for ds in stride(from: Float(-0.06), through: 0.06, by: 0.02) {
                for ky in -3...3 { for kx in -3...3 {
                    let s = base.s * (1 + ds)
                    let dy = base.dy + Float(ky) * span * 0.01, dx = base.dx + Float(kx) * span * 0.01
                    let i = score(s, dy, dx, base.flip)
                    if i > best.iou { best = (i, s, dy, dx, base.flip) }
                } }
            }
        }
        return PhotoFit(azim: v.azim, mirror: v.mirror, flipped: best.flip, iou: best.iou,
                        scale: best.s, dy: best.dy, dx: best.dx, silY: scy, silX: scx)
    }

    /// The photo resampled into the silhouette grid (RGB in 0...1). Background pixels take the
    /// colour of the nearest foreground pixel, so edges never bleed the backdrop into the texture.
    static func alignedImage(_ v: PhotoView, fit: PhotoFit, res: Int) -> [Float] {
        guard let pb = bbox(v.width, v.height, { v.alpha($0, $1) >= 128 }) else {
            return [Float](repeating: 0.5, count: res * res * 3)
        }
        let pcy = Float(pb.r0 + pb.r1) / 2, pcx = Float(pb.c0 + pb.c1) / 2
        var out = [Float](repeating: 0, count: res * res * 3)
        var valid = [Bool](repeating: false, count: res * res)
        for r in 0..<res {
            let rr = fit.flipped ? Float(res - 1 - r) : Float(r)
            let py = pcy + (rr - fit.silY - fit.dy) / fit.scale
            for c in 0..<res {
                let px = pcx + (Float(c) - fit.silX - fit.dx) / fit.scale
                let xi = Int(px), yi = Int(py)
                guard xi >= 0, yi >= 0, xi < v.width, yi < v.height, v.alpha(xi, yi) >= 128 else { continue }
                let sx = v.mirror ? v.width - 1 - xi : xi
                let o = (yi * v.width + sx) * 4, q = (r * res + c) * 3
                out[q] = Float(v.rgba[o]) / 255; out[q+1] = Float(v.rgba[o+1]) / 255; out[q+2] = Float(v.rgba[o+2]) / 255
                valid[r * res + c] = true
            }
        }
        // nearest-foreground fill (multi-source BFS)
        var queue: [Int] = []; queue.reserveCapacity(res * res)
        for i in 0..<(res * res) where valid[i] { queue.append(i) }
        var head = 0
        while head < queue.count {
            let i = queue[head]; head += 1
            let r = i / res, c = i % res
            for (dr, dc) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nr = r + dr, nc = c + dc
                guard nr >= 0, nc >= 0, nr < res, nc < res else { continue }
                let j = nr * res + nc
                if valid[j] { continue }
                valid[j] = true
                out[j*3] = out[i*3]; out[j*3+1] = out[i*3+1]; out[j*3+2] = out[i*3+2]
                queue.append(j)
            }
        }
        return out
    }
}
