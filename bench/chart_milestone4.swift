// AppKit raster rendering, fed exclusively by the recorded measurement JSON.
import AppKit
import Foundation
let directory = CommandLine.arguments[1]
func read(_ name: String) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: directory + "/" + name))) as! [String: Any]
}
let summary = try read("summary.json")
let metadata = try read("metadata.json")
let hardware = metadata["hardware"] as! [String: Any]
let results = summary["benchmarks"] as! [[String: Any]]
func result(_ format: String, _ implementation: String) -> [String: Any] {
    results.first { ($0["label"] as! String) == "big" && ($0["format"] as! String) == format &&
        ($0["implementation"] as! String) == implementation && ($0["scenario"] as! String) == "short" }!
}
func number(_ obj: [String: Any], _ key: String) -> Double { (obj[key] as! NSNumber).doubleValue }
let width = 1320, height = 1150
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8,
    samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: width * 4, bitsPerPixel: 32)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)!
NSColor(calibratedWhite: 0.98, alpha: 1).setFill()
NSRect(x: 0, y: 0, width: width, height: height).fill()
func text(_ s: String, _ x: Double, _ y: Double, _ size: Double = 18, _ bold: Bool = false) {
    (s as NSString).draw(at: NSPoint(x: x, y: y), withAttributes: [.font: bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size),
        .foregroundColor: NSColor(calibratedWhite: 0.12, alpha: 1)])
}
let blue = NSColor(calibratedRed: 0.13, green: 0.43, blue: 0.73, alpha: 1)
let green = NSColor(calibratedRed: 0.12, green: 0.57, blue: 0.40, alpha: 1)
let gray = NSColor(calibratedWhite: 0.56, alpha: 1)
func bars(_ entries: [(String, Double, NSColor)], _ y: Double, _ unit: String) {
    let maximum = entries.map { $0.1 }.max()!
    for (i, entry) in entries.enumerated() {
        let py = y - Double(i) * 48
        text(entry.0, 48, py + 7)
        entry.2.setFill()
        NSRect(x: 285, y: py, width: 750 * entry.1 / maximum, height: 33).fill()
        text(String(format: "%.2f %@", entry.1, unit), 1060, py + 7, 20, true)
    }
}
text("Qwen2.5-7B-Instruct: 4-bit Metal inference", 48, 1090, 30, true)
text("7,615,616,512 parameters · \(hardware["chip"]!) · \(hardware["memory"]!) · AC power · Low Power Mode off", 48, 1053)
text("Q4_0: 32 weights per FP16 scale; all matrices quantized. F32 activations and KV cache.", 48, 1023, 17)
text("47 prompt / 64 output tokens · median total throughput, three repeats", 48, 964, 23, true)
let fp16 = result("f16", "engine"), q4 = result("q4_0", "engine"), llama = result("q4_0", "llama.cpp")
bars([("Engine FP16", number(fp16, "median_total_tokens_per_second"), gray),
      ("Engine Q4_0", number(q4, "median_total_tokens_per_second"), blue),
      ("llama.cpp Q4_0", number(llama, "median_total_tokens_per_second"), green)], 909, "tok/s")
text("Load excluded. Timing, warmup and EOS differences are documented in metadata.json.", 285, 766, 16)
text("Engine peak physical footprint · same 47 / 64 workload", 48, 711, 23, true)
bars([("FP16", number(fp16, "peak_physical_footprint_bytes") / pow(2,30), gray),
      ("Q4_0", number(q4, "peak_physical_footprint_bytes") / pow(2,30), blue)], 657, "GiB")
text("Pinned WikiText-2 sample · 2,040 targets · lower perplexity is better", 48, 546, 23, true)
let quality = summary["perplexity"] as! [[String: Any]]
for (i, p) in quality.enumerated() {
    text((p["model"] as! String) == "small" ? "Qwen2.5-0.5B" : "Qwen2.5-7B", 48, 498 - Double(i)*38, 20, true)
    text(String(format: "FP16 %.4f     Q4_0 %.4f     change %+.2f%%", number(p,"fp16"), number(p,"q4_0"), number(p,"relative_change_percent")), 285, 498-Double(i)*38, 20)
}
text("Ten-minute continuous engine Q4_0 run · total tokens/s per request", 48, 396, 23, true)
let lines = try String(contentsOfFile: directory + "/soak.jsonl", encoding: .utf8).split(separator: "\n")
let samples = try lines.map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }.filter { ($0["type"] as! String) == "sample" }
let maxTime = number(samples.last!, "end_ms")/1000
let maxRate = samples.map { number($0,"tokens_per_second") }.max()! * 1.1
let plot = NSRect(x: 90, y: 154, width: 1120, height: 185)
gray.setStroke(); let axes = NSBezierPath(); axes.move(to: NSPoint(x:plot.minX,y:plot.maxY)); axes.line(to:NSPoint(x:plot.minX,y:plot.minY)); axes.line(to:NSPoint(x:plot.maxX,y:plot.minY)); axes.stroke()
let path = NSBezierPath(); path.lineWidth = 2; blue.setStroke()
for (i,s) in samples.enumerated() {
    let point = NSPoint(x:plot.minX + plot.width * number(s,"end_ms")/1000/maxTime, y:plot.minY+plot.height*number(s,"tokens_per_second")/maxRate)
    if i == 0 { path.move(to:point) } else { path.line(to:point) }
}
path.stroke()
text("0", 65, 145, 15); text(String(format:"%.1f",maxRate), 48, 326, 15)
text("0 s", 90, 127, 15); text(String(format:"%.0f s",maxTime), 1160, 127, 15)
let soak = summary["soak"] as! [String: Any]
text(String(format:"Initial %.2f → sustained %.2f tok/s. No thermal throttling claim.", number(soak["initial"] as! [String:Any],"total_tokens_per_second"), number(soak["sustained"] as! [String:Any],"total_tokens_per_second")), 285, 89, 18, true)
text("Source: \(directory)/summary.json · rerun: bash bench/milestone4.sh", 48, 43, 16)
NSGraphicsContext.restoreGraphicsState()
try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:directory+"/quantization.png"))
print("Wrote \(directory)/quantization.png")
