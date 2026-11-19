// Native macOS plotting, no external packages. Reads only measured benchmark JSON.
import AppKit
import Foundation

func json(_ path: String) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
}
func number(_ row: [String: Any], _ key: String) -> Double { (row[key] as! NSNumber).doubleValue }
let directory = CommandLine.arguments[1]
let metadata = try json(directory + "/metadata.json")
let cases = metadata["cases"] as! [[String: Any]]
func entry(_ name: String) -> [String: Any] { cases.first { ($0["name"] as! String) == name }! }
func summary(_ name: String) -> [String: Any] { entry(name)["summary"] as! [String: Any] }
let width = 1200, height = 860
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: width * 4, bitsPerPixel: 32)!
let context = NSGraphicsContext(bitmapImageRep: bitmap)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = context
NSColor(calibratedWhite: 0.98, alpha: 1).setFill()
NSRect(x: 0, y: 0, width: width, height: height).fill()
func text(_ string: String, _ x: Double, _ y: Double, _ size: Double = 19, bold: Bool = false) {
    let font = bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size)
    (string as NSString).draw(at: NSPoint(x: x, y: y), withAttributes: [.font: font, .foregroundColor: NSColor(calibratedWhite: 0.12, alpha: 1)])
}
func fmt(_ n: Double) -> String { String(format: "%.2f", n) }
text("CPU decoding with KV caching", 48, 800, 32, bold: true)
let hardware = metadata["hardware"] as! [String: Any]
text("\(hardware["chip"]!) · \(hardware["memory"]!) · one engine thread · three repeats, medians", 48, 763, 19)
text("F32 storage/cache, F64 reductions. Load excluded from timing. No thermal-soak claim.", 48, 733, 18)
func panel(_ label: String, _ prefix: String, _ y: Double) {
    text(label, 48, y + 118, 24, bold: true)
    let uncached = number(summary(prefix + "-uncached"), "median_tokens_per_second")
    let cached = number(summary(prefix + "-cached"), "median_tokens_per_second")
    let maximum = max(uncached, cached)
    for (i, row) in [("Full recomputation", uncached), ("KV cache", cached)].enumerated() {
        let position = y + 65 - Double(i) * 57
        text(row.0, 48, position + 8, 19)
        (i == 0 ? NSColor(calibratedRed: 0.51, green: 0.56, blue: 0.64, alpha: 1) : NSColor(calibratedRed: 0.13, green: 0.43, blue: 0.73, alpha: 1)).setFill()
        NSRect(x: 260, y: position, width: max(2, 650 * row.1 / maximum), height: 36).fill()
        text("\(fmt(row.1)) tokens/s", 930, position + 8, 20, bold: true)
    }
    text("Overall throughput; independent horizontal scale in each panel. Ratio: \(fmt(cached / uncached))×", 260, y - 28, 16)
}
panel("GPT-2 · 5 prompt tokens, 8 output tokens", "gpt2-short", 565)
panel("GPT-2 · 512 prompt tokens, 128 output tokens", "gpt2-long", 335)
let qwen = summary("qwen-chat-cached")
let qwenCase = entry("qwen-chat-cached")
text("Qwen2.5-0.5B-Instruct · BF16 checkpoint expanded to F32", 48, 225, 24, bold: true)
text("\(qwenCase["prompt_tokens"]!) prompt tokens · \(qwenCase["output_tokens"]!) output tokens · KV cache", 48, 192, 19)
text("\(fmt(number(qwen, "median_tokens_per_second"))) overall tokens/s", 48, 147, 24, bold: true)
text("\(fmt(number(qwen, "median_first_token_ms"))) ms first token", 425, 147, 24, bold: true)
text("\(fmt(number(qwen, "peak_rss_bytes") / 1048576)) MiB peak RSS", 820, 147, 24, bold: true)
text("RSS includes BF16 expansion and resident mappings during load; it is a process high-water mark.", 48, 105, 17)
text("Source: \(directory)/*.json · reproduce: bash bench/milestone2.sh", 48, 55, 17)
NSGraphicsContext.restoreGraphicsState()
try bitmap.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: directory + "/cpu-cache.png"))
print("Wrote \(directory)/cpu-cache.png")
