#!/usr/bin/env ruby
require 'json'
require 'digest'
require 'pathname'
out = ARGV.fetch(0)
raise 'use repo-relative evidence' if Pathname.new(out).absolute? || out.split('/').include?('..')
def read(path); JSON.parse(File.read(path)); end
meta = read(File.join(out, 'metadata.json'))
raise 'measurements incomplete' unless meta.fetch('status') == 'measured' && meta.fetch('benchmarks').size == 12 && meta.fetch('perplexity').size == 4
meta.fetch('benchmarks').select { |b| b['label'] == 'big' && b['format'] == 'q4_0' && b['implementation'] == 'engine' }.each do |b|
  raise 'large model peak exceeds physical memory' unless [b['peak_rss_bytes'], b['peak_physical_footprint_bytes'], b['peak_metal_allocated_bytes']].max < meta.fetch('hardware').fetch('physical_memory_bytes')
end
reports = %w[reference qwen-reference metal-kernels packed-kernels metal-reference packed-f16-reference packed-q4_0-reference big-f16-reference big-q4_0-reference]
reports.each { |name| raise "#{name} failed" unless read(File.join(out, name + '.json')).fetch('passed') }
raise 'full suite failed' unless File.read(File.join(out, 'verification-exit-code.txt')).strip == '0'
warnings = Dir[File.join(out, '*-tests.txt'), File.join(out, '*-reference.txt'), File.join(out, 'verification.txt'), File.join(out, 'release-*.txt')]
  .flat_map { |p| File.readlines(p).grep(/warning:/i).map { |line| [p, line.strip] } }
raise "warnings in acceptance: #{warnings}" unless warnings.empty?
meta.fetch('binary_sha256').each { |p, sha| raise "binary changed: #{p}" unless Digest::SHA256.file(p).hexdigest == sha }
meta.fetch('source_sha256').each { |p, sha| raise "source changed after measurement: #{p}" unless Digest::SHA256.file(p).hexdigest == sha }
matches = Dir[File.join(out, '*-quantization-match.json')].sort.map { |p| [File.basename(p), read(p)] }.to_h
raise 'missing quantization audits' unless matches.size == 4
raise 'quantization policy mismatch' unless matches.values.all? { |x| x.fetch('format_policy_matched') }
soak = read(File.join(out, 'soak-summary.json'))
raise 'short soak' unless soak.fetch('elapsed_ms') >= 600_000
raise 'power conditions changed' unless soak.fetch('thermal_observations').all? { |x| x.fetch('power').values_at('on_ac','low_power_mode_off') == [true,true] }
quality = %w[small big].map do |label|
  a, b = %w[f16 q4_0].map { |f| read(File.join(out, "#{label}-#{f}-ppl.json")) }
  raise 'perplexity targets differ' unless a['targets'] == 2040 && b['targets'] == 2040
  {model: label, targets: a['targets'], fp16: a['perplexity'], q4_0: b['perplexity'],
   absolute_change: b['perplexity'] - a['perplexity'], relative_change_percent: 100.0 * (b['perplexity']/a['perplexity']-1)}
end
summary = {machine_verification_complete: true, human_review_complete: false, exercise_complete: false, quiz_complete: false,
  warnings: 0, verified_reports: reports, native_packed_kernel_cases: read(File.join(out, 'packed-kernels.json')).fetch('cases').size,
  all_baseline_tensor_payloads_byte_identical: matches.values.all? { |x| x.fetch('all_payloads_byte_identical') },
  quantization_audits: matches.transform_values { |x| {tensors: x.fetch('tensors').size, all_payloads_byte_identical: x['all_payloads_byte_identical'],
    differing_bytes: x.fetch('tensors').sum { |t| t.fetch('differing_bytes') }} },
  perplexity: quality, benchmarks: meta.fetch('benchmarks'), soak: soak,
  limitations: ['7B-class checkpoint has 7,615,616,512 parameters; no 8B checkpoint is claimed',
    'perplexity uses 2,040 scored targets from a pinned small sample, not the full benchmark',
    'no temperature or GPU frequency telemetry; no thermal throttling claim',
    'baseline timing, warmup and EOS-policy differences are documented in metadata.json',
    'Xcode GUI review, hosted CI and all human review/exercises/quizzes remain pending']}
File.write(File.join(out, 'summary.json'), JSON.pretty_generate(summary) + "\n")
table = ["| Model | Format / implementation | Prompt / output | Total tok/s | Decode tok/s | Peak RSS GiB | Peak footprint GiB |",
         "|---|---|---:|---:|---:|---:|---:|"]
meta.fetch('benchmarks').each do |b|
  table << format('| %s | %s / %s | %d / %d | %.3f | %.3f | %.3f | %.3f |', b['label'], b['format'], b['implementation'],
    b['prompt_tokens'], b['output_tokens'], b['median_total_tokens_per_second'], b['median_decode_tokens_per_second'],
    b['peak_rss_bytes']/2.0**30, b['peak_physical_footprint_bytes']/2.0**30)
end
File.write(File.join(out, 'benchmark-table.md'), table.join("\n") + "\n")
puts 'Milestone 4 evidence audit passed; human review remains pending.'
