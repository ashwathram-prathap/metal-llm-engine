#!/usr/bin/env ruby
require 'json'
require 'digest'
require 'open3'

root = ARGV.fetch(0, 'bench/results/perf-q4')
read = ->(file) { JSON.parse(File.read(file)) }
verify = root + '/verification'
raise 'full verification failed' unless File.read(verify + '/exit-code.txt').strip == '0' && File.read(verify + '/test-all-exit-code.txt').strip == '0'
logs = Dir[verify + '/*.txt']
raise 'verification warning' if logs.any? { |p| File.read(p).match?(/warning:/i) }
reports = %w[reference qwen-reference metal-kernels packed-kernels metal-reference packed-f16-reference packed-q4_0-reference big-f16-reference big-q4_0-reference]
reports.each { |name| raise "#{name} failed" unless read.call(verify + '/' + name + '.json').fetch('passed') }
before = read.call(root + '/before/metadata.json')
%w[kernels/packed.metal src/metal/ops.cpp include/engine/metal/params.h].each do |path|
  source, error, status = Open3.capture3('git', 'show', before.fetch('git_parent') + ':' + path)
  raise error unless status.success?
  raise "before performance source differs from base: #{path}" unless Digest::SHA256.hexdigest(source) == before.fetch('source_sha256').fetch(path)
end
before.fetch('source_sha256').each do |path, hash|
  next unless path.start_with?('tests/') || path == 'tools/test_all.sh' || path.match?(%r{\Atools/.*reference\.py\z})
  next if path == 'tests/quant_metal.cpp'
  raise "original test source changed: #{path}" unless Digest::SHA256.file(path).hexdigest == hash
end
original_source, error, status = Open3.capture3('git', 'show', before.fetch('git_parent') + ':tests/quant_metal.cpp')
raise error unless status.success?
marker = '        report["passed"] = true;'
prefix, suffix = original_source.split(marker, 2)
current = File.read('tests/quant_metal.cpp')
raise 'original packed test body changed' unless suffix && current.start_with?(prefix) && current.end_with?(marker + suffix)
original = read.call('bench/results/milestone4/packed-kernels.json')
packed = read.call(verify + '/packed-kernels.json')
raise 'packed tolerances changed' unless %w[atol rtol].all? { |k| original.fetch(k) == packed.fetch(k) }
original.fetch('cases').each_with_index do |c, i|
  raise 'original packed case changed' unless %w[name values exact].all? { |k| c.fetch(k) == packed.fetch('cases').fetch(i).fetch(k) }
end
summary = read.call(root + '/summary.json')
raise 'greedy mismatch' unless summary.fetch('rows').all? { |r| r.fetch('greedy_ids_unchanged') }
raise 'decode regression: revert the kernel' unless summary.fetch('all_four_decode_workloads_improved')
byte_reports = %w[0.5b 7b].map { |size| read.call(verify + '/' + size + '-byte-match.json') }
raise 'Q4 bytes differ' unless byte_reports.all? { |r| r.fetch('all_payloads_byte_identical') && r.fetch('format_policy_matched') }
audit = {passed: true, requested_ac_validation_met: summary.fetch('requested_ac_validation_met'),
  warning_count: 0, original_test_sources_and_cases_retained: true,
  original_packed_cases: original.fetch('cases').size, total_packed_cases: packed.fetch('cases').size,
  reference_reports_passed: reports, original_tolerances_retained: true,
  model_payloads_unchanged: summary.fetch('model_payloads_unchanged'),
  all_four_greedy_sequences_unchanged: true, all_four_decode_workloads_improved: true}
File.write(root + '/audit.json', JSON.pretty_generate(audit) + "\n")
puts JSON.pretty_generate(audit)
