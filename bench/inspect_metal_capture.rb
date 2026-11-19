#!/usr/bin/env ruby
# Inspect only the recorded artifact. This is not an Xcode GUI review or a
# substitute for the independent kernel/model numerical acceptance suites.
require 'json'
require 'digest'
require 'pathname'
require 'open3'

output = ARGV.fetch(0)
def relative(path)
  raise 'use a repo-relative path without parent traversal' if Pathname.new(path).absolute? || path.split('/').include?('..')
  path
end
relative(output)
raise 'capture command failed' unless File.read(File.join(output, 'capture-exit-code.txt')).strip == '0'
trace = relative(File.read(File.join(output, 'capture-path.txt')).strip)
raise 'capture bundle missing' unless File.directory?(trace)
entries = Dir[File.join(trace, '**', '*')].sort
# Metal deduplicates identical buffers with local symlinks. Check the target
# lexically and reject chains before any file read can leave the capture bundle.
links = entries.select { |p| File.symlink?(p) }.map do |path|
  target = File.readlink(path)
  raise 'capture link must name a sibling file' unless target == File.basename(target) && target != '.' && target != '..'
  resolved = File.join(File.dirname(path), target)
  raise 'capture link chain or missing target' if File.symlink?(resolved) || !File.file?(resolved)
  {path: path, target: target}
end
files = entries.reject { |p| File.symlink?(p) }.select { |p| File.file?(p) }
raise 'empty capture bundle' if files.empty? || files.sum { |p| File.size(p) } == 0
inventory = files.map do |path|
  {path: path, bytes: File.size(path), sha256: Digest::SHA256.file(path).hexdigest}
end
metadata = {}
captured_frames = nil
files.select { |p| File.extname(p) == '.plist' || File.basename(p) == 'metadata' }.each do |path|
  raw, error, status = Open3.capture3('plutil', '-convert', 'json', '-o', '-', path)
  raise "cannot inspect capture metadata: #{error}" unless status.success?
  # Raw plist contents may include system paths. Only document the top-level
  # field names here; the original artifact remains in the ignored cache.
  parsed = JSON.parse(raw)
  metadata[path] = parsed.is_a?(Hash) ? parsed.keys.sort : parsed.class.name
  if File.basename(path) == 'metadata'
    captured_frames = parsed.fetch('DYCaptureEngine.captured_frames_count')
    raise 'capture contains no frames' unless captured_frames.is_a?(Integer) && captured_frames > 0
  end
end
raise 'Metal capture metadata missing' unless captured_frames
report = {artifact_verified: true, trace: trace, files: inventory, local_buffer_aliases: links,
  captured_frames: captured_frames,
  total_bytes: inventory.sum { |r| r[:bytes] }, plist_fields: metadata,
  inspection: 'nonempty capture bundle, validated sibling buffer aliases, readable property lists where present, sizes and SHA-256 inventory',
  xcode_gui_reviewed: false, human_review: 'pending',
  limitation: 'artifact integrity does not prove dispatch correctness; kernel/logit suites are independent',
  command: ['ruby', 'bench/inspect_metal_capture.rb', output]}
File.write(File.join(output, 'capture-integrity.json'), JSON.pretty_generate(report) + "\n")
puts JSON.pretty_generate(report.reject { |key, _| key == :files })
