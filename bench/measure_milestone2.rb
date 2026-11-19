#!/usr/bin/env ruby
require 'json'
require 'open3'
require 'digest'
require 'time'
require 'pathname'

def capture(*command)
  out, err, status = Open3.capture3(*command)
  raise "#{command.first} failed: #{err}" unless status.success?
  out.strip
end

def median(values)
  sorted = values.sort
  middle = sorted.length / 2
  sorted.length.odd? ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0
end

def write_json(path, value)
  File.write(path, JSON.pretty_generate(value) + "\n")
end

output = ARGV.fetch(0)
raise 'use a repo-relative output path' if Pathname.new(output).absolute? || output.split('/').include?('..')
engine = 'build/release/llm'
h = JSON.parse(capture('system_profiler', 'SPHardwareDataType', '-json')).fetch('SPHardwareDataType').first
hardware = {chip: h.fetch('chip_type'), model: h.fetch('machine_model'), machine: h.fetch('machine_name'),
            memory: h.fetch('physical_memory'), cpu_topology: h.fetch('number_processors'),
            os: capture('sw_vers'), architecture: capture('uname', '-m')}
paths = Dir['src/**/*', 'include/**/*', 'tests/**/*', 'tools/**/*', 'bench/*', 'CMake*', '.github/workflows/*']
  .select { |p| File.file?(p) && !p.include?('__pycache__') && !p.include?('.bootstrap') }.sort
metadata = {recorded_at_utc: Time.now.utc.iso8601, hardware: hardware,
  toolchain: {clang: capture('clang++', '--version').lines.first(3).join.strip, cmake: capture('cmake', '--version'),
              xcode: capture('xcodebuild', '-version'), ruby: RUBY_DESCRIPTION,
              build: 'Release, C++20, -O3 -DNDEBUG, -ffp-contract=off; no fast-math'},
  git_parent: capture('git', 'rev-parse', 'HEAD'), git_status: capture('git', 'status', '--short'),
  source_sha256: paths.to_h { |p| [p, Digest::SHA256.file(p).hexdigest] },
  engine_binary_sha256: Digest::SHA256.file(engine).hexdigest,
  backend: 'naive_cpu', engine_threads: 1,
  quantization: {scheme: 'none', group_size: nil},
  precision: 'F32 weights/activations/cache, F64 reductions; Qwen checkpoint BF16 expanded exactly at load',
  timing_scope: 'load/tokenization excluded; first token includes prefill + selection; decode is subsequent steps only',
  warmup_policy: 'one prompt-only forward per process, cache cleared before each sample',
  power_and_temperature: 'not controlled or measured', thermal_soak: false,
  rss_scope: 'process high-water RSS including mapping/conversion, tokenizer, activations and cache; independent process per case',
  reference_reports: ['gpt2-reference.json', 'qwen-reference.json'], cases: []}
write_json(File.join(output, 'metadata.json'), metadata)

# The exact long workload is saved as IDs, avoiding token-count drift or hidden truncation.
gpt_dir = 'models/gpt2'
qwen_dir = 'models/qwen2.5-0.5b-instruct'
long_text = 'The engine reads weights from a memory-mapped file. The CPU computes attention over the previous tokens. '
base = JSON.parse(capture(engine, 'tokenize', '--model', gpt_dir, '--prompt', long_text)).fetch('ids')
long_ids = (base * (512 / base.length + 1)).first(512)
long_file = File.join(output, 'gpt2-long-prompt.json')
write_json(long_file, long_ids)
qwen_text = 'Explain why caching attention keys and values speeds up language model generation. Keep it concise.'
qwen_ids = JSON.parse(capture(engine, 'chat-template', '--model', qwen_dir, '--prompt', qwen_text)).fetch('ids')
qwen_file = File.join(output, 'qwen-prompt.json')
write_json(qwen_file, qwen_ids)

scenarios = [
  ['gpt2-short', gpt_dir, 'tools/gpt2-manifest.json', ['--prompt', 'The capital of France is'], 8, [false, true]],
  ['gpt2-long', gpt_dir, 'tools/gpt2-manifest.json', ['--ids', long_file], 128, [false, true]],
  ['qwen-chat', qwen_dir, 'tools/qwen2-manifest.json', ['--ids', qwen_file], 64, [true]]
]
scenarios.each do |label, directory, manifest_path, input, generated_count, cache_modes|
  sequence = nil
  cache_modes.each do |cached|
    name = "#{label}-#{cached ? 'cached' : 'uncached'}"
    command = [engine, 'bench', '--model', directory, *input, '--max-new-tokens', generated_count.to_s,
               '--cache', cached.to_s, '--repeat', '3', '--warmup', '1']
    puts "Measuring #{name}: #{generated_count} output tokens, 3 repeats"; STDOUT.flush
    start = Time.now
    raw = JSON.parse(capture(*command))
    samples = raw.fetch('samples')
    sequences = samples.map { |s| s.fetch('generated_ids') }
    raise 'incomplete or nondeterministic benchmark' unless sequences.uniq.length == 1 && sequences.first.length == generated_count
    raise 'cached and uncached output differs' if sequence && sequence != sequences.first
    sequence = sequences.first
    throughput = samples.map { |s| s.fetch('tokens_per_second') }
    summary = {median_tokens_per_second: median(throughput), min_tokens_per_second: throughput.min, max_tokens_per_second: throughput.max,
               median_first_token_ms: median(samples.map { |s| s.fetch('first_token_ms') }),
               median_decode_tokens_per_second: median(samples.map { |s| (generated_count - 1) * 1000.0 / s.fetch('decode_ms') }),
               peak_rss_bytes: raw.fetch('peak_rss_bytes')}
    manifest = JSON.parse(File.read(manifest_path))
    tensor_header = File.open(File.join(directory, 'model.safetensors'), 'rb') do |file|
      length = file.read(8).unpack1('Q<')
      JSON.parse(file.read(length))
    end
    learned = tensor_header.reject { |key, _| key == '__metadata__' || key.end_with?('.attn.bias', '.attn.masked_bias') }
    evidence = {name: name, recorded_at_utc: Time.now.utc.iso8601, command: command, hardware: hardware,
      model: manifest.fetch('model'), revision: manifest.fetch('revision'), model_manifest: manifest_path,
      model_config: JSON.parse(File.read(File.join(directory, 'config.json'))),
      checkpoint_file_bytes: File.size(File.join(directory, 'model.safetensors')),
      parameter_count: learned.values.sum { |tensor| tensor.fetch('shape').inject(1, :*) },
      checkpoint_precision: manifest.fetch('precision'), runtime_precision: 'F32', reduction_precision: 'F64',
      quantization: 'none', backend: 'naive_cpu', engine_threads: 1, kv_cache: cached,
      prompt_tokens: raw.fetch('prompt_ids').length, output_tokens: generated_count, warmups: 1, repeats: 3,
      context_capacity: raw.fetch('context_capacity'), sampling: 'greedy, fixed length; EOS ignored',
      raw: raw, summary: summary, process_wall_seconds: Time.now - start}
    write_json(File.join(output, name + '.json'), evidence)
    metadata[:cases] << {name: name, file: name + '.json', prompt_tokens: evidence[:prompt_tokens], output_tokens: generated_count,
                         model: evidence[:model], revision: evidence[:revision], kv_cache: cached, summary: summary}
    write_json(File.join(output, 'metadata.json'), metadata)
    puts JSON.pretty_generate(summary); STDOUT.flush
  end
end
# Attach provenance to reference evidence while preserving every original field.
['gpt2-reference.json', 'qwen-reference.json'].each do |name|
  path = File.join(output, name)
  next unless File.file?(path)
  reference = JSON.parse(File.read(path))
  reference['hardware'] = hardware
  reference['benchmark_driver'] = 'bash bench/milestone2.sh'
  reference['quantization'] = 'none'
  write_json(path, reference)
end
puts "Saved #{metadata[:cases].length} measured workloads to #{output}"
