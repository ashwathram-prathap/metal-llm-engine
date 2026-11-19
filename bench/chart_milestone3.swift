// Render only recorded numbers; an unavailable backend is a label, never a zero bar.
import AppKit
import Foundation
let directory = CommandLine.arguments[1]
func read(_ path: String) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
}
let metadata = try read(directory + "/metadata.json")
let summary = try read(directory + "/summary.json")
let cases = metadata["cases"] as! [[String: Any]]
func entry(_ name: String) -> [String: Any] { cases.first { ($0["name"] as! String) == name }! }
func rate(_ row: [String: Any]) -> Double? {
    guard let result = row["summary"] as? [String: Any] else { return nil }
    return (result["median_tokens_per_second"] as! NSNumber).doubleValue
}
let width = 1200, height = 900
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: width * 4, bitsPerPixel: 32)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)!
NSColor(calibratedWhite: 0.98, alpha: 1).setFill()
NSRect(x: 0, y: 0, width: width, height: height).fill()
func text(_ s: String, _ x: Double, _ y: Double, _ size: Double = 18, _ bold: Bool = false) {
    let font = bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size)
    (s as NSString).draw(at: NSPoint(x: x, y: y), withAttributes: [.font: font, .foregroundColor: NSColor(calibratedWhite: 0.12, alpha: 1)])
}
func bar(_ name: String, _ value: Double?, _ maximum: Double, _ y: Double, _ color: NSColor) {
    text(name, 48, y + 8)
    guard let value = value else {
        text("Not measured: GPU unavailable", 270, y + 8, 20, true)
        return
    }
    color.setFill()
    NSRect(x: 270, y: y, width: 650 * value / maximum, height: 35).fill()
    text(String(format: "%.2f tokens/s", value), 945, y + 8, 20, true)
}
let blue = NSColor(calibratedRed: 0.13, green: 0.43, blue: 0.73, alpha: 1)
let grey = NSColor(calibratedWhite: 0.57, alpha: 1)
let hardware = metadata["hardware"] as! [String: Any]
let power = metadata["initial_power"] as! [String: Any]
let battery = (power["on_battery"] as! Bool) ? "battery" : "AC reported"
let low = (power["low_power_mode_enabled"] as! Bool) ? "Low Power Mode on" : "Low Power Mode off"
let verified = summary["verified"] as! [String: Any]
let gpuPassed = verified["full_test_all_passed"] as! Bool
text(gpuPassed ? "Milestone 3: verified CPU and Metal measurements" : "Milestone 3: measured results and open GPU checks", 48, 840, 30, true)
text("\(hardware["chip"]!) · \(hardware["memory"]!) · \(battery) · \(low)", 48, 803)
text("F32 storage; CPU F64 / Metal F32 reductions. Three repeats, load excluded. No thermal claim.", 48, 773, 17)
for (label, prefix, y) in [("Qwen2.5-0.5B · 47 prompt / 64 output tokens", "qwen-short", 590.0),
                          ("Qwen2.5-0.5B · 512 prompt / 128 output tokens", "qwen-long", 375.0)] {
    text(label, 48, y + 105, 24, true)
    let cpu = rate(entry(prefix + "-cpu")), gpu = rate(entry(prefix + "-metal"))
    let maximum = max(cpu ?? 0, gpu ?? 0, 0.01)
    bar("CPU, cached", cpu, maximum, y + 48, grey)
    bar("Metal, cached", gpu, maximum, y, blue)
    text("Independent horizontal scale per workload; missing values are not speed estimates.", 270, y - 29, 16)
}
text("GPT-2 uncached recheck · 5 prompt / 8 output tokens", 48, 277, 24, true)
let reproduction = summary["gpt2_reproduction"] as! [String: Any]
let historical = (reproduction["historical_median_tokens_per_second"] as! NSNumber).doubleValue
let current = rate(entry("gpt2-short-uncached-cpu"))!
bar("Milestone 1", historical, max(historical, current), 216, grey)
bar("Current conditions", current, max(historical, current), 166, blue)
text("Historical power was not recorded. Difference does not establish a power or thermal cause.", 270, 126, 16)
text("Source: \(directory)/summary.json · rerun: bash bench/milestone3.sh", 48, 70, 17)
NSGraphicsContext.restoreGraphicsState()
try bitmap.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: directory + "/cpu-metal.png"))
print("Wrote \(directory)/cpu-metal.png")
