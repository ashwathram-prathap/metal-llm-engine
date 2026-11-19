#!/usr/bin/env ruby
require 'json'
require 'open3'
require 'digest'
require 'time'
require 'pathname'

def capture(*command)
  stdout, stderr, status = Open3.capture3(*command)
  raise "#{command.first} failed: #{stderr.strip}" unless status.success?
  stdout.strip
end

def median(values)
  sorted = values.sort
  sorted.fetch(sorted.length / 2)
end

def save(path, object)
  File.write(path, JSON.pretty_generate(object) + "\n")
end

def power
  battery = capture('pmset', '-g', 'batt')
  low = capture('pmset', '-g').lines.grep(/lowpowermode/i).join.strip
  raise 'Low Power Mode state unavailable' if low.empty?
  {at_utc: Time.now.utc.iso8601, battery: battery, low_power_mode: low,
   on_battery: battery.include?("Now drawing from 'Battery Power'"), low_power_mode_enabled: low.match?(/lowpowermode\s+1\b/)}
end

output = ARGV.fetch(0)
raise 'use a repo-relative output path' if Pathname.new(output).absolute? || output.split('/').include?('..')
engine = 'build/release/llm'
h = JSON.parse(capture('system_profiler', 'SPHardwareDataType', '-json')).fetch('SPHardwareDataType').first
hardware = {chip: h.fetch('chip_type'), machine: h.fetch('machine_name'), model: h.fetch('machine_model'),
            memory: h.fetch('physical_memory'), cpu_topology: h.fetch('number_processors'),
            os: capture('sw_vers'), architecture: capture('uname', '-m')}
paths = Dir['src/**/*', 'include/**/*', 'kernels/**/*', 'tests/**/*', 'tools/*', 'bench/*', 'CMake*', '.github/workflows/*']
  .select { |p| File.file?(p) }.sort
probe_text, probe_stderr, probe_status = Open3.capture3('build/release/metal_probe')
probe = JSON.parse(probe_text)
save(File.join(output, 'gpu-probe.json'), probe)
metadata = {recorded_at_utc: Time.now.utc.iso8601, hardware: hardware, initial_power: power,
  toolchain: {clang: capture('clang++', '--version').lines.first(3).join.strip,
              metal: capture('xcrun', 'metal', '--version').lines.first(3).join.strip,
              xcode: capture('xcodebuild', '-version'), cmake: capture('cmake', '--version').lines.first.strip,
              reference_python: JSON.parse(capture('.venv/bin/python', '-c',
                'import json,ssl,sys; print(json.dumps({"version":sys.version,"ssl":ssl.OPENSSL_VERSION}))')),
              reference_packages: capture('.venv/bin/python', '-m', 'pip', 'freeze').lines.map(&:strip),
              metal_cpp: 'macOS15_iOS18, SHA256 0433df1e0ab13c2b0becbd78665071e3fa28381e9714a3fce28a497892b8a184'},
  git_parent: capture('git', 'rev-parse', 'HEAD'), source_sha256: paths.to_h { |p| [p, Digest::SHA256.file(p).hexdigest] },
  binary_sha256: [engine, 'build/release/qwen.metallib', 'build/release/metal_bench', 'build/release/metal_probe', 'build/release/metal_tests']
    .to_h { |p| [p, Digest::SHA256.file(p).hexdigest] },
  gpu_probe: probe, gpu_probe_exit_code: probe_status.exitstatus, gpu_probe_stderr: probe_stderr.strip,
  cpu_threads: 1, quantization: {scheme: 'none', group_size: nil}, runtime_precision: 'F32 weights/activations/cache',
  reduction_precision: {cpu: 'F64', metal: 'F32; no fast math, no implicit FMA contraction'},
  timing_scope: 'loading/tokenization excluded; first token includes prefill + selection; decode covers subsequent tokens',
  warmup_policy: 'one prompt forward; fresh request/cache per sample; three measured repeats',
  thermal_soak: false, power_policy: 'record before and after each workload; no power setting changes',
  status: 'in_progress', cases: []}
meta_file = File.join(output, 'metadata.json')
save(meta_file, metadata)
qwen_dir = 'models/qwen2.5-0.5b-instruct'
short_ids = JSON.parse(capture(engine, 'chat-template', '--model', qwen_dir, '--prompt',
  'Explain why caching attention keys and values speeds up language model generation. Keep it concise.')).fetch('ids')
raise "short prompt must be 47 tokens, got #{short_ids.size}" unless short_ids.size == 47
long_text = 'The engine stores attention keys and values for earlier tokens. This avoids recomputing their projections when a new token arrives. '
base = JSON.parse(capture(engine, 'tokenize', '--model', qwen_dir, '--prompt', long_text)).fetch('ids')
long_ids = (base * (512 / base.size + 1)).first(512)
short_file, long_file = File.join(output, 'qwen-short-prompt.json'), File.join(output, 'qwen-long-prompt.json')
save(short_file, short_ids); save(long_file, long_ids)
scenarios = [
  ['gpt2-short-uncached', 'models/gpt2', 'tools/gpt2-manifest.json', ['--prompt', 'The capital of France is'], 5, 8, false, ['cpu']],
  ['qwen-short', qwen_dir, 'tools/qwen2-manifest.json', ['--ids', short_file], 47, 64, true, ['cpu', 'metal']],
  ['qwen-long', qwen_dir, 'tools/qwen2-manifest.json', ['--ids', long_file], 512, 128, true, ['cpu', 'metal']]
]
scenarios.each do |label, dir, manifest_file, input, prompt_count, count, cached, backends|
  previous = nil
  backends.each do |backend|
    name = label + '-' + backend
    manifest = JSON.parse(File.read(manifest_file))
    if backend == 'metal' && !probe_status.success?
      metadata[:cases] << {name: name, status: 'blocked', reason: probe.fetch('error'), prompt_tokens: prompt_count,
                           output_tokens: count, model: manifest.fetch('model'), revision: manifest.fetch('revision')}
      save(meta_file, metadata)
      next
    end
    command = [engine, 'bench', '--model', dir, '--backend', backend, *input, '--max-new-tokens', count.to_s,
               '--cache', cached.to_s, '--repeat', '3', '--warmup', '1']
    puts "Measuring #{name} (#{prompt_count}/#{count}), three repeats"; STDOUT.flush
    before = power
    started = Time.now.utc.iso8601
    raw = JSON.parse(capture(*command))
    after = power
    samples = raw.fetch('samples')
    sequences = samples.map { |s| s.fetch('generated_ids') }
    raise 'benchmark length or determinism mismatch' unless sequences.uniq.size == 1 && sequences.first.size == count && raw.fetch('prompt_ids').size == prompt_count
    raise 'CPU and Metal greedy output differs' if previous && sequences.first != previous
    previous = sequences.first
    tps = samples.map { |s| s.fetch('tokens_per_second') }
    summary = {median_tokens_per_second: median(tps), min_tokens_per_second: tps.min, max_tokens_per_second: tps.max,
      median_first_token_ms: median(samples.map { |s| s.fetch('first_token_ms') }),
      median_decode_tokens_per_second: median(samples.map { |s| 1000.0 * (count - 1) / s.fetch('decode_ms') }),
      peak_rss_bytes: raw.fetch('peak_rss_bytes')}
    record = {name: name, started_at_utc: started, ended_at_utc: Time.now.utc.iso8601, command: command,
      hardware: hardware, power_before: before, power_after: after, model: manifest.fetch('model'), revision: manifest.fetch('revision'),
      model_manifest: manifest_file, model_config: JSON.parse(File.read(File.join(dir, 'config.json'))),
      checkpoint_precision: manifest.fetch('precision'), precision: 'F32', reduction_precision: backend == 'cpu' ? 'F64' : 'F32',
      quantization: 'none', backend: backend, prompt_tokens: prompt_count, output_tokens: count, kv_cache: cached,
      warmups: 1, repeats: 3, sampling: 'greedy, fixed length, ignores EOS', raw: raw, summary: summary}
    file = name + '.json'; save(File.join(output, file), record)
    metadata[:cases] << {name: name, status: 'measured', file: file, model: record[:model], revision: record[:revision],
      prompt_tokens: prompt_count, output_tokens: count, summary: summary}
    save(meta_file, metadata)
    puts JSON.generate(summary); STDOUT.flush
  end
end
before = power
stdout, stderr, status = Open3.capture3('build/release/metal_bench', qwen_dir, File.join(output, 'kernel-timings.json'))
kernels = JSON.parse(stdout)
kernels.merge!('hardware' => hardware, 'power_before' => before, 'power_after' => power,
               'model' => JSON.parse(File.read('tools/qwen2-manifest.json')).fetch('model'),
               'revision' => JSON.parse(File.read('tools/qwen2-manifest.json')).fetch('revision'),
               'command' => ['build/release/metal_bench', qwen_dir, File.join(output, 'kernel-timings.json')],
               'exit_code' => status.exitstatus, 'stderr' => stderr.strip)
save(File.join(output, 'kernel-timings.json'), kernels)
metadata[:status] = probe_status.success? && status.success? ? 'measurements_complete' : 'gpu_blocked_cpu_measurements_complete'
save(meta_file, metadata)
puts "Measurement status: #{metadata[:status]}"
