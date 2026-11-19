#!/usr/bin/env ruby
# Consistency audit, not an acceptance bypass. It can succeed while complete=false.
require 'json'
require 'digest'
require 'pathname'
output = ARGV.fetch(0)
raise 'use a repo-relative output path' if Pathname.new(output).absolute? || output.split('/').include?('..')
read = ->(name) { JSON.parse(File.read(File.join(output, name))) }
metadata = read.call('metadata.json')
summary = read.call('summary.json')
metadata.fetch('source_sha256').each { |path, hash| raise "source changed: #{path}" unless Digest::SHA256.file(path).hexdigest == hash }
metadata.fetch('binary_sha256').each { |path, hash| raise "binary changed: #{path}" unless Digest::SHA256.file(path).hexdigest == hash }
old = JSON.parse(File.read('bench/results/milestone1/cpu.json'))
current = read.call('gpt2-short-uncached-cpu.json').fetch('raw')
raise 'GPT-2 workload changed' unless old.fetch('prompt_ids') == current.fetch('prompt_ids')
raise 'GPT-2 historical output changed' unless old.fetch('samples').first.fetch('generated_ids') == current.fetch('samples').first.fetch('generated_ids')
historical_rates = old.fetch('samples').map { |s| s.fetch('tokens_per_second') }
current_rates = current.fetch('samples').map { |s| s.fetch('tokens_per_second') }
ratio = summary.fetch('gpt2_reproduction').fetch('current_over_historical_ratio')
qwen = read.call('qwen-reference.json')
previous_qwen = JSON.parse(File.read('bench/results/milestone2/qwen-reference.json'))
raise 'Qwen CPU reference inputs changed' unless qwen.fetch('logit_cases').map { |c| c.fetch('token_ids') } == previous_qwen.fetch('logit_cases').map { |c| c.fetch('token_ids') }
raise 'Qwen tolerance changed' unless qwen.fetch('atol') == 0.001 && qwen.fetch('rtol') == 0.0001
counts = %w[release sanitize].to_h do |mode|
  text = File.read(File.join(output, mode + '-tests.txt'))
  [mode, text.scan(/(\d+) [^\n]*checks passed/).flatten.map(&:to_i).sum]
end
raise 'native CPU checks missing' unless counts.values.all? { |n| n >= 298 }
paths = Dir[File.join(output, '**', '*')].select { |p| File.file?(p) && File.extname(p) != '.png' }
paths.each do |path|
  text = File.read(path)
  raise "absolute checkout/user path in #{path}" if text.include?(Dir.pwd) || text.match?(%r{/Users/[^/\s]+/})
end
observations = [metadata.fetch('initial_power')]
metadata.fetch('cases').select { |c| c.fetch('status') == 'measured' }.each do |row|
  evidence = read.call(row.fetch('file'))
  raise 'model revision missing' if evidence.fetch('revision').empty?
  raise 'prompt length wrong' unless evidence.fetch('raw').fetch('prompt_ids').size == row.fetch('prompt_tokens')
  evidence.fetch('raw').fetch('samples').each do |s|
    raise 'output length wrong' unless s.fetch('generated_ids').size == row.fetch('output_tokens')
  end
  observations += [evidence.fetch('power_before'), evidence.fetch('power_after')]
end
result = {evidence_consistent: true, milestone_complete: summary.fetch('complete'),
  full_test_all_passed: summary.fetch('verified').fetch('full_test_all_passed'),
  hardware: metadata.fetch('hardware'), power_observations: observations,
  any_battery_power: observations.any? { |p| p.fetch('on_battery') },
  any_low_power_mode: observations.any? { |p| p.fetch('low_power_mode_enabled') },
  native_cpu_checks: counts, gpt2_historical_prompt_and_generated_ids_match: true,
  gpt2_current_minus_historical_percent: 100 * (ratio - 1),
  gpt2_observed_sample_ranges_overlap: [historical_rates.min, current_rates.min].max <= [historical_rates.max, current_rates.max].min,
  qwen_cpu_reference_inputs_unchanged: true,
  source_and_binary_hashes_match: true, saved_artifact_paths_are_repo_relative: true,
  audit_script: 'bench/audit_milestone3.rb', audit_script_sha256: Digest::SHA256.file(__FILE__).hexdigest}
File.write(File.join(output, 'audit.json'), JSON.pretty_generate(result) + "\n")
puts JSON.pretty_generate(result.reject { |key, _| key == :power_observations })
