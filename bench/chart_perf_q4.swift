// Render recorded throughput only; no external plotting dependencies.
import AppKit
import Foundation
let directory = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "bench/results/perf-q4"
let data = try Data(contentsOf: URL(fileURLWithPath: directory + "/summary.json"))
let summary = try JSONSerialization.jsonObject(with: data) as! [String: Any]
let rows = summary["rows"] as! [[String: Any]]
let hardware = summary["hardware"] as! [String: Any]
func number(_ row: [String: Any], _ key: String) -> Double { (row[key] as! NSNumber).doubleValue }
let width = 1400, height = 1050
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: width * 4, bitsPerPixel: 32)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)!
NSColor(calibratedWhite: 0.98, alpha: 1).setFill()
NSRect(x: 0, y: 0, width: width, height: height).fill()
func text(_ value: String, _ x: Double, _ y: Double, _ size: Double = 18, _ bold: Bool = false) {
    (value as NSString).draw(at: NSPoint(x: x, y: y), withAttributes: [
        .font: bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size),
        .foregroundColor: NSColor(calibratedWhite: 0.12, alpha: 1)])
}
let gray = NSColor(calibratedWhite: 0.55, alpha: 1)
let blue = NSColor(calibratedRed: 0.12, green: 0.40, blue: 0.72, alpha: 1)
let green = NSColor(calibratedRed: 0.12, green: 0.55, blue: 0.36, alpha: 1)
text("Q4 Metal decode: before and after", 45, 987, 34, true)
let power = (summary["on_ac"] as! Bool) ? "AC power" : "Battery Power; requested AC validation unmet"
text("\(hardware["chip"]!) · \(hardware["memory"]!) · \(power) · Low Power Mode off", 45, 950, 20)
text("Qwen2.5 Instruct · byte-identical group-32 Q4_0 weights across engines · F32 KV cache", 45, 919, 19)
for (i, row) in rows.enumerated() {
    let y = 855.0 - Double(i) * 190
    let model = (row["model"] as! String) == "big" ? "7B" : "0.5B"
    text("\(model) · \(row["prompt_tokens"]!)/\(row["output_tokens"]!) prompt/output", 45, y, 23, true)
    text(String(format: "%.2fx engine decode speedup", number(row, "decode_speedup")), 880, y, 23, true)
    let values: [(String, Double, NSColor)] = [
        ("Engine before", number(row, "before_decode"), gray),
        ("Engine after", number(row, "after_decode"), blue),
        ("llama.cpp rerun", number(row, "llama_after_decode"), green)]
    let maximum = values.map { $0.1 }.max()!
    for (j, entry) in values.enumerated() {
        let py = y - 43 - Double(j) * 37
        text(entry.0, 45, py + 5)
        entry.2.setFill()
        NSRect(x: 240, y: py, width: 850 * entry.1 / maximum, height: 28).fill()
        text(String(format: "%.3f tok/s", entry.1), 1110, py + 4, 19, true)
    }
}
text("Three-repeat medians; loading/tokenization excluded. Bars use a separate scale for each workload.", 45, 89, 18)
text("Engine decode includes greedy sampling; llama.cpp eval excludes sampling. Warmup/EOS differences in metadata.", 45, 60, 17)
text("Source: \(directory)/summary.json · rerun: bash bench/perf_q4.sh before|after [--battery]", 45, 31, 16)
NSGraphicsContext.restoreGraphicsState()
try bitmap.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: directory + "/decode.png"))
print("Wrote \(directory)/decode.png")
