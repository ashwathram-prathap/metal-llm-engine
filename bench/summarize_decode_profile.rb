#!/usr/bin/env ruby
require 'json'

directory = ARGV.fetch(0)
report = JSON.parse(File.read(File.join(directory, 'profile.json')))
raise 'profile failed' unless report.fetch('passed')
samples = report.fetch('samples').map { |s| JSON.parse(File.read(File.join(directory, s.fetch('file')))) }
def median(values)
  values.sort.fetch(values.size / 2)
end
kernels = samples.first.fetch('dispatches').map { |r| r.fetch('kernel') }.uniq.map do |name|
  groups = samples.map { |s| s.fetch('dispatches').select { |r| r.fetch('kernel') == name } }
  counts = groups.map(&:size)
  raise 'dispatch count changed' unless counts.uniq.size == 1
  sums = groups.map { |rs| rs.sum { |r| r.fetch('gpu_ms') } }
  bytes = groups.map { |rs| rs.sum { |r| r.fetch('linear', {}).fetch('weight_bytes', 0) } }
  payloads = groups.map { |rs| rs.sum { |r| l = r.fetch('linear', {}); %w[weight_bytes input_bytes bias_bytes].sum { |k| l.fetch(k, 0) } } }
  raise 'payload changed' unless bytes.uniq.size == 1 && payloads.uniq.size == 1
  {kernel: name, dispatches: counts.first, summed_gpu_ms_samples: sums, median_summed_gpu_ms: median(sums),
   weight_bytes: bytes.first > 0 ? bytes.first : nil, read_payload_bytes: payloads.first > 0 ? payloads.first : nil,
   weight_gb_per_second: bytes.first > 0 ? bytes.first / median(sums) / 1e6 : nil,
   read_payload_gb_per_second: payloads.first > 0 ? payloads.first / median(sums) / 1e6 : nil}
end
summary = {model: report.fetch('model'), precision: report.fetch('precision'), prompt_tokens: report.fetch('prompt_ids').size,
  decode_tokens: 1, method: samples.first.fetch('method'), limitation: samples.first.fetch('limitation'),
  median_uninstrumented_host_ms: median(report.fetch('samples').map { |s| s.fetch('uninstrumented_host_ms') }),
  median_summed_gpu_ms: median(samples.map { |s| s.fetch('summed_dispatch_gpu_ms') }), kernels: kernels}
File.write(File.join(directory, 'summary.json'), JSON.pretty_generate(summary) + "\n")
lines = ['| Kernel | Dispatches | Summed GPU ms (median) | Matrix bytes | Read payload bytes | Weight GB/s | Payload GB/s |',
         '|---|---:|---:|---:|---:|---:|---:|']
kernels.each do |r|
  lines << format('| %s | %d | %.6f | %s | %s | %s | %s |', r[:kernel], r[:dispatches], r[:median_summed_gpu_ms],
    r[:weight_bytes] || '-', r[:read_payload_bytes] || '-',
    r[:weight_gb_per_second] ? format('%.3f', r[:weight_gb_per_second]) : '-',
    r[:read_payload_gb_per_second] ? format('%.3f', r[:read_payload_gb_per_second]) : '-')
end
File.write(File.join(directory, 'table.md'), lines.join("\n") + "\n")
puts JSON.pretty_generate(summary)
