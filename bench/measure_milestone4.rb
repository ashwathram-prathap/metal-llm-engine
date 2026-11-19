#!/usr/bin/env ruby
require 'json'
require 'open3'
require 'digest'
require 'time'
require 'pathname'
require 'shellwords'

$stdout.sync = true
OUT = ARGV.fetch(0)
OPTIONS = ARGV.drop(1)
DECODE_ONLY = OPTIONS.include?('--decode-only')
BATTERY_RUN = OPTIONS.include?('--battery')
raise 'usage: measure_milestone4.rb OUTPUT [--decode-only [--battery]]' unless
  (OPTIONS - %w[--decode-only --battery]).empty? && OPTIONS.uniq == OPTIONS && (!BATTERY_RUN || DECODE_ONLY)
raise 'use a repo-relative output path' if Pathname.new(OUT).absolute? || OUT.split('/').include?('..')
ROOT = Dir.pwd
SESSION_LOG = 'bench/results/session-log-2026-11-19.txt'
def save(name, data)
  File.write(File.join(OUT, name), JSON.pretty_generate(data) + "\n")
end
def log(command)
  File.open(SESSION_LOG, 'a') { |f| f.puts "#{Time.now.utc.iso8601} cwd=. #{Shellwords.join(command)}" }
end
def capture(*command)
  log(command)
  out, err, status = Open3.capture3(*command)
  raise "#{command.first} failed: #{err.gsub(ROOT + '/', '')}" unless status.success?
  out.strip
end
def power
  battery = capture('pmset', '-g', 'batt')
  low = capture('pmset', '-g').lines.grep(/lowpowermode/i).join.strip
  expected = BATTERY_RUN ? "'Battery Power'" : "'AC Power'"
  raise 'power source / Low Power Mode precondition failed' unless battery.include?(expected) && low.match?(/lowpowermode\s+0\b/)
  {at_utc: Time.now.utc.iso8601, battery: battery, low_power_mode: low, on_ac: !BATTERY_RUN, low_power_mode_off: true}
end
def thermal
  {at_utc: Time.now.utc.iso8601, pmset_therm: capture('pmset', '-g', 'therm'), power: power}
end
def median(values)
  s = values.sort; s.fetch(s.length / 2)
end
def run_json(name, command)
  before = power; log(command)
  out, err, status = Open3.capture3(*command)
  File.write(File.join(OUT, name + '.stderr.txt'), err.gsub(ROOT + '/', ''))
  raise "#{name} failed: #{err}" unless status.success?
  data = JSON.parse(out)
  save(name + '.json', data)
  {file: name + '.json', command: command, before_power: before, after_power: power, data: data}
end

hardware = JSON.parse(capture('system_profiler', 'SPHardwareDataType', '-json')).fetch('SPHardwareDataType').first
log(['llama-completion', '--version'])
version_out, version_err, version_status = Open3.capture3('llama-completion', '--version')
raise 'cannot read llama.cpp version' unless version_status.success?
metadata = {recorded_at_utc: Time.now.utc.iso8601,
  measurement_scope: DECODE_ONLY ? 'Q4 throughput only; no perplexity, FP16 throughput or soak' : 'full milestone 4',
  power_requirement: BATTERY_RUN ? 'Explicit battery diagnostic; does not fulfill requested AC validation' : 'AC power required',
  hardware: {chip: hardware.fetch('chip_type'), model: hardware.fetch('machine_model'), memory: hardware.fetch('physical_memory'),
    physical_memory_bytes: capture('sysctl', '-n', 'hw.memsize').to_i, os: capture('sw_vers'), architecture: capture('uname', '-m')}, power: power,
  git_parent: capture('git', 'rev-parse', 'HEAD'),
  llama_version: (version_out + version_err).strip,
  toolchain: {clang: capture('clang++', '--version').lines.first(3).join.strip,
    metal: capture('xcrun', 'metal', '--version').lines.first(3).join.strip,
    xcode: capture('xcodebuild', '-version'), cmake: capture('cmake', '--version').lines.first.strip,
    python: JSON.parse(capture('.venv/bin/python', '-c', 'import json,sys,ssl; print(json.dumps({"version":sys.version,"ssl":ssl.OPENSSL_VERSION}))'))},
  reference_packages: capture('.venv/bin/python', '-m', 'pip', 'freeze').lines.map(&:strip),
  source_sha256: Dir['src/**/*', 'include/**/*', 'kernels/**/*', 'tests/**/*', 'tools/*', 'bench/*', 'CMake*'].select { |p| File.file?(p) }.sort.to_h { |p| [p, Digest::SHA256.file(p).hexdigest] },
  binary_sha256: %w[build/release/llm build/release/llm_eval build/release/llm_quantize build/release/qwen.metallib].to_h { |p| [p, Digest::SHA256.file(p).hexdigest] },
  quantization: {format: 'Q4_0', group_size: 32, scale: 'IEEE binary16, signed', block_bytes: 18,
    bits_per_matrix_weight_including_scale: 4.5, policy: 'all rank-two tensors Q4_0; rank-one norms/biases F32'},
  engine_activation_and_cache_precision: 'F32', engine_reduction: 'F32, no fast math or implicit FMA contraction',
  baseline_cache_precision: 'F32 K and V; baseline internal arithmetic is not forced identical',
  engine_cache_capacity: 'grows to fit the request, powers of two', baseline_context_tokens: 2048,
  timing_scope: 'loading and tokenization excluded; fresh KV cache per request; three repeats',
  baseline_differences: ['engine warms one full prompt; llama.cpp uses its built-in graph warmup',
    'llama.cpp reserves a 2048-token context; engine cache grows with the request; memory comparisons must account for this and file-backed mappings',
    'GGUF token 128247 (</s>) is explicitly CONTROL, matching the pinned runtime auto-reclassification; source HF tokenizer unchanged; exact benchmark prompt IDs checked',
    'llama.cpp uses optimized fused kernels and its default auto flash attention; engine uses separate attention kernels',
    'llama.cpp --ignore-eos masks end-of-generation tokens; engine continues fixed-length greedy sampling through EOS',
    'llama.cpp eval timing excludes sampling; engine decode timing includes greedy selection; both total times include sampling',
    'baseline each repeat loads in a new process; engine loads once for three repeats; load time excluded from both'],
  status: 'in_progress', models: [], benchmarks: [], perplexity: []}
raise 'unexpected llama.cpp baseline build' unless metadata[:llama_version].include?('b1b770d')
save('metadata.json', metadata)

[['small', 'qwen2.5-0.5b', 'tools/qwen2-manifest.json'], ['big', 'qwen2.5-7b', 'tools/qwen7b-manifest.json']].each do |label, stem, manifest_path|
  manifest = JSON.parse(File.read(manifest_path))
  model_record = {label: label, checkpoint: manifest.fetch('model'), revision: manifest.fetch('revision'), license: manifest.fetch('license'), formats: {}}
  (DECODE_ONLY ? %w[q4_0] : %w[f16 q4_0]).each do |format|
    directory = "models/#{stem}-instruct-#{format}"
    model_record[:formats][format] = {directory: directory, quantization: JSON.parse(File.read(directory + '/quantization.json')),
      safetensors_sha256: Digest::SHA256.file(directory + '/model.safetensors').hexdigest,
      gguf_sha256: Digest::SHA256.file("models/gguf/#{stem}-#{format}.gguf").hexdigest}
    unless DECODE_ONLY
      result = run_json("#{label}-#{format}-ppl", ['build/release/llm_eval', 'ppl', '--model', directory, '--ids', File.join(OUT, "#{label}-ppl-ids.json")])
      metadata[:perplexity] << result.merge(label: label, format: format)
    end
    [['short',47,64], ['long',512,128]].each do |scenario, prompt, output|
      name = "#{label}-#{format}-#{scenario}-engine"
      result = run_json(name, ['build/release/llm', 'bench', '--backend', 'metal', '--model', directory,
        '--ids', File.join(OUT, scenario + '-ids.json'), '--max-new-tokens', output.to_s, '--repeat', '3', '--warmup', '1'])
      data = result.fetch(:data)
      raise 'engine prompt/output length mismatch' unless data.fetch('prompt_ids').size == prompt && data.fetch('samples').all? { |s| s.fetch('generated_ids').size == output }
      samples = data.fetch('samples')
      result.delete(:data)
      result.merge!(label: label, format: format, implementation: 'engine', scenario: scenario, prompt_tokens: prompt, output_tokens: output,
        median_total_tokens_per_second: median(samples.map { |s| s.fetch('tokens_per_second') }),
        median_decode_tokens_per_second: median(samples.map { |s| 1000.0 * (output-1) / s.fetch('decode_ms') }),
        median_first_token_ms: median(samples.map { |s| s.fetch('first_token_ms') }),
        peak_physical_footprint_bytes: data.fetch('peak_physical_footprint_bytes'), peak_rss_bytes: data.fetch('peak_rss_bytes'),
        peak_metal_allocated_bytes: data.fetch('peak_metal_allocated_bytes'))
      metadata[:benchmarks] << result
      save('metadata.json', metadata)
      puts "Measured #{name}"
    end
  end
  metadata[:models] << model_record
  [['short',47,64], ['long',512,128]].each do |scenario, prompt, output|
    name = "#{label}-q4_0-#{scenario}-llama"
    command = ['/usr/bin/time', '-l', 'llama-completion', '--model', "models/gguf/#{stem}-q4_0.gguf",
      '--binary-file', File.join(OUT, scenario + '-prompt.txt'), '--n-predict', output.to_s, '--ctx-size', '2048',
      '--threads', '1', '--threads-batch', '1', '--gpu-layers', '99', '--cache-type-k', 'f32', '--cache-type-v', 'f32',
      '--temp', '0', '--seed', '19', '--repeat-penalty', '1', '--samplers', 'temperature', '--ignore-eos',
      '--no-conversation', '--simple-io', '--verbose-prompt', '--no-display-prompt', '--perf', '--verbosity', '4', '--log-colors', 'off']
    samples = []
    before = power
    3.times do |repeat|
      log(command)
      out, err, status = Open3.capture3(*command)
      File.write(File.join(OUT, "#{name}-#{repeat}.stdout.txt"), out)
      File.write(File.join(OUT, "#{name}-#{repeat}.stderr.txt"), err.gsub(ROOT + '/', ''))
      raise "#{name} failed" unless status.success?
      raise "#{name} emitted a warning" if err.match?(/\bW\s|warning:/i)
      offload = err.match(/offloaded (\d+)\/(\d+) layers to GPU/)
      raise 'baseline did not fully offload or use F32 KV' unless offload && offload[1] == offload[2] && err.include?('K (f32)') && err.include?('V (f32)')
      ids = err.scan(/\bI\s+(\d+)\s+->/).flatten.map(&:to_i)
      raise 'baseline token IDs differ' unless ids == JSON.parse(File.read(File.join(OUT, scenario + '-ids.json')))
      prefill = err.match(/prompt eval time\s*=\s*([\d.]+) ms\s*\/\s*(\d+) tokens/)
      decode = err.match(/\bI\s+common_perf_print:\s+eval time\s*=\s*([\d.]+) ms\s*\/\s*(\d+) runs/)
      total = err.match(/total time\s*=\s*([\d.]+) ms/)
      raise 'baseline evaluated lengths differ' unless prefill && decode && total && prefill[2].to_i == prompt && decode[2].to_i == output-1
      samples << {prompt_ids: ids, output_tokens: output, prefill_ms: prefill[1].to_f, decode_ms: decode[1].to_f,
        offloaded_layers: offload[1].to_i, flash_attention_enabled: err.include?('Flash Attention enabled'),
        total_ms: total[1].to_f, total_tokens_per_second: 1000.0 * output / total[1].to_f,
        decode_tokens_per_second: 1000.0 * (output-1) / decode[1].to_f,
        peak_rss_bytes: err.match(/(\d+)\s+maximum resident set size/)[1].to_i,
        peak_physical_footprint_bytes: err.match(/(\d+)\s+peak memory footprint/)[1].to_i}
    end
    save(name + '.json', {command: command, samples: samples})
    metadata[:benchmarks] << {label: label, format: 'q4_0', implementation: 'llama.cpp', scenario: scenario,
      file: name + '.json', command: command, before_power: before, after_power: power, prompt_tokens: prompt, output_tokens: output,
      median_total_tokens_per_second: median(samples.map { |s| s[:total_tokens_per_second] }),
      median_decode_tokens_per_second: median(samples.map { |s| s[:decode_tokens_per_second] }),
      median_prefill_ms: median(samples.map { |s| s[:prefill_ms] }),
      peak_physical_footprint_bytes: samples.map { |s| s[:peak_physical_footprint_bytes] }.max,
      peak_rss_bytes: samples.map { |s| s[:peak_rss_bytes] }.max}
    save('metadata.json', metadata)
    puts "Measured #{name}"
  end
end

if DECODE_ONLY
  metadata[:final_power] = power
  metadata[:status] = 'measured'
  save('metadata.json', metadata)
  puts 'All Q4 throughput measurements complete.'
  exit
end

# A single loaded engine process continuously performs fixed-size requests for
# at least ten minutes. Monitor after complete JSON records without pausing it.
command = ['build/release/llm_eval', 'soak', '--model', 'models/qwen2.5-7b-instruct-q4_0',
  '--ids', File.join(OUT, 'short-ids.json'), '--seconds', '600', '--output-tokens', '64']
observations = [thermal]; samples = []; finish = nil; last_observation = 0
log(command)
File.open(File.join(OUT, 'soak.jsonl'), 'w') do |file|
  Open3.popen3(*command) do |stdin, stdout, stderr, wait|
    stdin.close
    error_reader = Thread.new { stderr.read }
    stdout.each_line do |line|
      file.write(line); file.flush
      item = JSON.parse(line)
      if item['type'] == 'sample'
        samples << item
        if item.fetch('end_ms') - last_observation >= 30_000
          observations << thermal; last_observation = item.fetch('end_ms')
          puts "Soak #{(last_observation / 1000).round}s"
        end
      elsif item['type'] == 'complete'
        finish = item
      end
    end
    error = error_reader.value
    File.write(File.join(OUT, 'soak.stderr.txt'), error.gsub(ROOT + '/', ''))
    raise "soak failed: #{error}" unless wait.value.success?
  end
end
observations << thermal
raise 'incomplete soak' unless finish && finish.fetch('elapsed_ms') >= 600_000 && samples.size > 2
def aggregate(samples)
  raise 'empty soak interval' if samples.empty?
  {requests: samples.size, total_tokens_per_second: 1000.0 * samples.sum { |s| s.fetch('generated_ids').size } / samples.sum { |s| s.fetch('elapsed_ms') },
    decode_tokens_per_second: 1000.0 * samples.sum { |s| s.fetch('generated_ids').size-1 } / samples.sum { |s| s.fetch('decode_ms') },
    interval_start_ms: samples.first.fetch('start_ms'), interval_end_ms: samples.last.fetch('end_ms')}
end
soak = {command: command, elapsed_ms: finish.fetch('elapsed_ms'), repeats: samples.size,
  initial: aggregate(samples.select { |s| s.fetch('start_ms') < 60_000 }),
  sustained: aggregate(samples.select { |s| s.fetch('end_ms') > finish.fetch('elapsed_ms') - 60_000 }),
  interval_policy: 'include complete requests intersecting first/last 60 seconds; report actual interval endpoints',
  initial_condition: 'starts after the preceding benchmarks, with one prompt warmup and no idle cooldown; initial does not mean a cold laptop',
  memory: finish.fetch('memory'), thermal_observations: observations,
  thermal_throttling_claimed: false,
  thermal_note: 'Throughput and pmset observations only. No temperature or GPU-frequency telemetry was collected; speed changes alone do not establish thermal throttling.'}
save('soak-summary.json', soak)
metadata[:soak] = {file: 'soak-summary.json', elapsed_ms: finish.fetch('elapsed_ms')}
metadata[:final_power] = power
metadata[:status] = 'measured'
save('metadata.json', metadata)
puts 'All milestone-4 measurements complete.'
