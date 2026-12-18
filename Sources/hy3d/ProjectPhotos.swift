import Foundation
import HunyuanPaintMLX

let projectPhotosFlagNames: Set<String> = ["front", "left", "back", "right", "o", "out", "tex", "res",
                                           "probe", "left-azim", "mirror"]

/// `hy3d project-photos MESH --front f.png [--left l.png --back b.png --right r.png] -o out.glb`
/// Textures MESH from the photos alone (no paint model). `--probe` only prints how each photo
/// fits every camera, to check the azimuth convention.
func cmdProjectPhotos(_ a: Args) throws {
    try rejectUnknownFlags(a, allowed: projectPhotosFlagNames)
    guard let meshPath = a.positional.first else { throw usageError("project-photos needs a mesh path") }
    let isModelr = meshPath.hasSuffix(".mesh") || meshPath.hasSuffix(".tmesh")
    guard let mesh = isModelr ? loadModelrMesh(meshPath, uvs: meshPath.hasSuffix(".tmesh"))
                              : Optional(loadMesh(meshPath)),
          mesh.faceCount > 0 else { throw usageError("cannot read mesh \(meshPath)") }
    let leftAzim = a.float("left-azim") ?? 90
    let mirror = a.flag("mirror")
    let slots: [(String, Float)] = [("front", 0), ("left", leftAzim), ("back", 180),
                                    ("right", (leftAzim + 180).truncatingRemainder(dividingBy: 360))]
    var views: [(String, PhotoView)] = []
    for (name, az) in slots {
        guard let p = a.str(name) else { continue }
        guard let v = PhotoView.load(URL(fileURLWithPath: p), azim: az, mirror: mirror) else {
            throw usageError("cannot read \(name) image \(p)")
        }
        views.append((name, v))
    }
    guard !views.isEmpty else { throw usageError("give at least --front") }

    if a.flag("probe") {
        for (name, v) in views {
            print("\(name):")
            for f in PhotoProjection.probe(mesh: mesh, view: v).prefix(4) { print("  \(f)") }
        }
        return
    }
    guard let out = a.str("o", "out") else { throw usageError("-o out.glb is required") }
    let t0 = Date()
    guard let r = PhotoProjection.paint(mesh: mesh, views: views.map(\.1), tex: a.int("tex") ?? 2048,
                                        res: a.int("res") ?? 1024, previewRes: 512,
                                        onProgress: { s, _ in print("[\(Int(-t0.timeIntervalSinceNow))s] \(s)") })
    else { throw usageError("projection failed") }
    for (n, f) in zip(views.map(\.0), r.fits) { print("\(n): \(f)") }
    print(String(format: "coverage %.1f%%, %.1f s", r.coverage * 100, -t0.timeIntervalSinceNow))
    if let p = r.previewPNG { try p.write(to: URL(fileURLWithPath: out + ".preview.png")) }
    try r.paint.albedoPNG.write(to: URL(fileURLWithPath: out + ".albedo.png"))
    try writeGLB(path: out, vertices: r.paint.vertices, faces: r.paint.faces, uvs: r.paint.uvs,
                 baseColorPNG: r.paint.albedoPNG, metallicRoughnessPNG: nil)
}

/// Modelr's `.mesh`: [i32 nV][i32 nF][f32 verts][f32 normals][u32 faces];
/// `.tmesh` adds [f32 uvs] before the faces.
func loadModelrMesh(_ path: String, uvs: Bool = false) -> LoadedMesh? {
    guard let d = FileManager.default.contents(atPath: path), d.count >= 8 else { return nil }
    let n = Int(d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: Int32.self) })
    let m = Int(d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: Int32.self) })
    let foff = 8 + n * (uvs ? 32 : 24)
    guard n > 0, m > 0, d.count >= foff + m * 12 else { return nil }
    var v = [Float](repeating: 0, count: n * 3), f = [UInt32](repeating: 0, count: m * 3)
    d.withUnsafeBytes { raw in
        for i in 0..<(n * 3) { v[i] = raw.loadUnaligned(fromByteOffset: 8 + i * 4, as: Float.self) }
        for i in 0..<(m * 3) { f[i] = raw.loadUnaligned(fromByteOffset: foff + i * 4, as: UInt32.self) }
    }
    return LoadedMesh(vertices: v, faces: f)
}
