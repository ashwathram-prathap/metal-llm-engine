#!/usr/bin/env ruby
# Diagnose a difference from a historical benchmark without changing Git metadata.
# Run only AFTER the main benchmark driver, to avoid CPU contention.
require 'json'
require 'open3'
require 'fileutils'
require 'digest'
require 'time'
ENV['GIT_OPTIONAL_LOCKS'] = '0'
output = ARGV.fetch(0)
raise 'finish the main benchmark first' unless File.file?(File.join(output, 'summary.json'))
metadata = JSON.parse(File.read(File.join(output, 'metadata.json')))
revision = 'ffc94a2d5138be0555d6c8a8a20880fcc43edcd2'
directory = '.cache/milestone1-recheck'
FileUtils.mkdir_p(directory)
root = Dir.pwd

def command(*args)
  out, err, status = Open3.capture3(*args)
  raise "#{args.first} failed: #{err}" unless status.success?
  out
end

def median(values)
  sorted = values.sort
  n = sorted.length
  n.odd? ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
end

command('git', 'archive', '--format=tar', "--output=#{directory}/source.tar", revision)
FileUtils.mkdir_p("#{directory}/source")
command('tar', '-xf', "#{directory}/source.tar", '-C', "#{directory}/source")
configuration = ['cmake', '-S', "#{directory}/source", '-B', "#{directory}/build", '-DCMAKE_BUILD_TYPE=Release',
                 "-DFETCHCONTENT_SOURCE_DIR_JSON=#{root}/.cache/json",
                 "-DFETCHCONTENT_SOURCE_DIR_PCRE2=#{root}/.cache/pcre2-10.46"]
config_log = command(*configuration)
build_log = command('cmake', '--build', "#{directory}/build", '--target', 'llm', '--parallel', '4')
File.write(File.join(output, 'milestone1-recheck-build.txt'), (config_log + build_log).gsub(root + '/', '').gsub(root, '.'))
puts 'Rechecking original milestone-1 and current uncached binaries in alternating order'; STDOUT.flush
runs = []
# Counterbalance order; every invocation has its own prompt warmup and three samples.
%w[milestone1 current current milestone1].each do |implementation|
  binary = implementation == 'milestone1' ? "#{directory}/build/llm" : 'build/release/llm'
  args = [binary, 'bench', '--model', 'models/gpt2', '--prompt', 'The capital of France is',
          '--max-new-tokens', '8', '--repeat', '3', '--warmup', '1']
  args += ['--cache', 'false'] if implementation == 'current'
  raw = JSON.parse(command(*args))
  runs << {implementation: implementation, command: args, raw: raw, binary_sha256: Digest::SHA256.file(binary).hexdigest}
end
sequences = runs.flat_map { |r| r[:raw].fetch('samples').map { |s| s.fetch('generated_ids') } }
raise 'historical/current output changed' unless sequences.uniq.length == 1 && sequences.first.length == 8
summaries = %w[milestone1 current].to_h do |name|
  samples = runs.select { |r| r[:implementation] == name }.flat_map { |r| r[:raw].fetch('samples') }
  [name, {median_tokens_per_second: median(samples.map { |s| s.fetch('tokens_per_second') }),
          median_first_token_ms: median(samples.map { |s| s.fetch('first_token_ms') }),
          measured_samples: samples.length}]
end
ratio = summaries.fetch('current').fetch(:median_tokens_per_second) / summaries.fetch('milestone1').fetch(:median_tokens_per_second)
report = {recorded_at_utc: Time.now.utc.iso8601, purpose: 'same-host check of historical/current uncached code; no causal thermal claim',
          historical_source_commit: revision, hardware: metadata.fetch('hardware'),
          model: 'openai-community/gpt2', revision: '607a30d783dfa663caf39e06633721c8d4cfcd7e',
          precision: 'F32 weights/activations; F64 reductions', quantization: 'none', backend: 'naive_cpu', engine_threads: 1,
          prompt_tokens: 5, output_tokens: 8, kv_cache: false, warmups_per_process: 1, repeats_per_process: 3,
          order: runs.map { |r| r[:implementation] }, environment_control: 'power and temperature not controlled or measured',
          timing_scope: metadata.fetch('timing_scope'), script_sha256: Digest::SHA256.file(__FILE__).hexdigest,
          summary: summaries, current_over_original_ratio: ratio, output_ids_identical: true, runs: runs}
File.write(File.join(output, 'milestone1-recheck.json'), JSON.pretty_generate(report) + "\n")
puts JSON.pretty_generate(report.reject { |key, _| key == :runs })
