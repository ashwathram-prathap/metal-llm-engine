#!/usr/bin/env ruby
require 'json'
require 'digest'
require 'pathname'
output = ARGV.fetch(0)
raise 'use a repo-relative output path' if Pathname.new(output).absolute? || output.split('/').include?('..')
read = ->(name) { JSON.parse(File.read(File.join(output, name))) }
meta = read.call('metadata.json')
%w[gpt2-reference.json qwen-reference.json].each do |file|
  report = read.call(file)
  raise "CPU reference failed: #{file}" unless report.fetch('passed')
  raise 'changed logit tolerance' unless report.fetch('atol') == 0.001 && report.fetch('rtol') == 0.0001
end
meta.fetch('source_sha256').each { |path, sha| raise "source changed after measurement: #{path}" unless Digest::SHA256.file(path).hexdigest == sha }
meta.fetch('binary_sha256').each { |path, sha| raise "binary changed after measurement: #{path}" unless Digest::SHA256.file(path).hexdigest == sha }
verification = File.read(File.join(output, 'verification.txt'))
raise 'CPU acceptance incomplete' unless verification.include?('CPU acceptance complete:')
warning_count = %w[release-configure.txt release-build.txt verification.txt release-tests.txt reference-tests.txt sanitize-tests.txt]
  .sum { |f| File.read(File.join(output, f)).scan(/warning:/i).size }
raise 'Release warnings' unless warning_count == 0
baseline = JSON.parse(File.read('bench/results/milestone1/metadata.json')).fetch('summary')
current = meta.fetch('cases').find { |c| c.fetch('name') == 'gpt2-short-uncached-cpu' }.fetch('summary')
historical = baseline.fetch('median_tokens_per_second')
now = current.fetch('median_tokens_per_second')
recheck = {historical_result: 'bench/results/milestone1/metadata.json', historical_median_tokens_per_second: historical,
  current_median_tokens_per_second: now, current_min_tokens_per_second: current.fetch('min_tokens_per_second'),
  current_max_tokens_per_second: current.fetch('max_tokens_per_second'), current_over_historical_ratio: now / historical,
  same_rate_when_rounded_to_two_decimals: format('%.2f', now) == format('%.2f', historical),
  historical_median_inside_current_sample_range: historical.between?(current.fetch('min_tokens_per_second'), current.fetch('max_tokens_per_second')),
  cause_of_difference: 'not established; historical power and temperature were not recorded'}
full_passed = File.read(File.join(output, 'verification-exit-code.txt')).strip == '0'
metal = read.call('metal-reference.json'); kernels = read.call('metal-kernels.json'); timing = read.call('kernel-timings.json')
review_path = File.join(output, 'capture-review.json')
reviewed = File.file?(review_path) && read.call('capture-review.json').fetch('reviewed')
integrity_path = File.join(output, 'capture-integrity.json')
artifact_verified = File.file?(integrity_path) && read.call('capture-integrity.json').fetch('artifact_verified')
verified = {release_warning_count: warning_count, cpu_acceptance_passed: true, full_test_all_passed: full_passed,
  native_metal_passed: kernels.fetch('passed'), metal_reference_passed: metal.fetch('passed'),
  kernel_timings_measured: timing.fetch('passed'),
  frame_capture_recorded: File.read(File.join(output, 'capture-exit-code.txt')).strip == '0',
  frame_capture_artifact_verified: artifact_verified,
  frame_capture_reviewed: reviewed, human_review: 'pending', hands_on_change: 'pending', quiz: 'pending'}
complete = verified.values_at(:cpu_acceptance_passed, :full_test_all_passed, :native_metal_passed,
  :metal_reference_passed, :kernel_timings_measured, :frame_capture_recorded, :frame_capture_artifact_verified).all? &&
  meta.fetch('cases').all? { |row| row.fetch('status') == 'measured' }
summary = {milestone: 3, complete: complete,
  completion_scope: 'implementation and machine verification; human review, exercise and quiz remain pending',
  status: complete ? 'verified_human_review_pending' : (full_passed ? 'frame_capture_inspection_pending' : 'gpu_acceptance_blocked'),
  verified: verified, gpu_probe: meta.fetch('gpu_probe'), gpt2_reproduction: recheck,
  benchmarks: meta.fetch('cases'), hardware: meta.fetch('hardware'), initial_power: meta.fetch('initial_power'),
  qwen_compared_logits_cpu_hf: read.call('qwen-reference.json').fetch('total_compared_logits'),
  qwen_cpu_max_abs_error: read.call('qwen-reference.json').fetch('max_abs_error')}
if kernels.fetch('passed') && metal.fetch('passed')
  summary[:metal_correctness] = {
    native_cases: kernels.fetch('cases').size,
    native_compared_values: kernels.fetch('cases').sum { |r| r.fetch('compared_values') },
    native_max_tolerance_fraction: kernels.fetch('cases').map { |r| r.fetch('max_tolerance_fraction') }.max,
    logit_cases: metal.fetch('cases').size,
    compared_logits: metal.fetch('cases').sum { |r| r.fetch('compared_logits') },
    max_abs_logit_error: metal.fetch('cases').map { |r| r.fetch('max_abs_error') }.max,
    max_logit_tolerance_fraction: metal.fetch('cases').map { |r| r.fetch('max_tolerance_fraction') }.max,
    greedy_sequences: metal.fetch('generation').size}
end
File.write(File.join(output, 'summary.json'), JSON.pretty_generate(summary) + "\n")
lines = ["# Milestone 3 evidence", '', "Status: #{summary[:status]}. Implementation/verification complete: #{complete}.", '',
  '## Generation measurements', '', '| Case | Prompt/output | Overall tokens/s | First token ms | Decode tokens/s |',
  '| --- | ---: | ---: | ---: | ---: |']
meta.fetch('cases').each do |row|
  if row['status'] == 'measured'
    s = row.fetch('summary')
    lines << format('| %s | %s/%s | %.4f | %.2f | %.4f |', row['name'], row['prompt_tokens'], row['output_tokens'],
      s['median_tokens_per_second'], s['median_first_token_ms'], s['median_decode_tokens_per_second'])
  else
    lines << "| #{row['name']} | #{row['prompt_tokens']}/#{row['output_tokens']} | blocked | blocked | blocked |"
  end
end
lines += ['', "GPT-2 historical median: #{format('%.4f', historical)} tokens/s; current: #{format('%.4f', now)}.",
  "Same rate rounded to two decimals: #{recheck[:same_rate_when_rounded_to_two_decimals]}.",
  "Historical median inside current three-sample range: #{recheck[:historical_median_inside_current_sample_range]}.",
  'No causal power or thermal claim follows from these measurements.', '', '## Per-kernel GPU timings', '']
if timing.fetch('passed')
  lines += ['| Kernel | Phase | Prompt/output | Median GPU ms/dispatch |', '| --- | --- | ---: | ---: |']
  timing.fetch('kernels').each { |r| lines << format('| %s | %s | %s/%s | %.6f |', r['kernel'], r['phase'], r['prompt_tokens'], r['output_tokens'], r['median_gpu_ms']) }
else
  lines << "Unavailable: #{timing.fetch('error')}. No kernel timing values are estimated."
end
lines += ['', 'Isolated warmed GPU command-buffer timing, distinct from full inference.',
  "Frame capture review: #{reviewed ? 'recorded in capture-review.json' : 'pending'}. Human review, hands-on change and quiz remain pending.", '']
File.write(File.join(output, 'summary.md'), lines.join("\n"))
puts JSON.pretty_generate(summary[:verified])
