#!/usr/bin/env ruby
# Validate saved evidence and derive the exact numbers used by the documentation.
require 'json'
require 'digest'
require 'pathname'
output = ARGV.fetch(0)
def read_json(path)
  JSON.parse(File.read(path))
end
metadata = read_json(File.join(output, 'metadata.json'))
qwen = read_json(File.join(output, 'qwen-reference.json'))
gpt2 = read_json(File.join(output, 'gpt2-reference.json'))
raise 'reference suite incomplete' unless qwen.fetch('passed') && gpt2.fetch('passed')
raise 'Qwen coverage missing' unless qwen.fetch('tokenizer_cases') >= 50 && qwen.fetch('logit_cases').length >= 5 &&
  qwen.fetch('logit_cases').any? { |r| r.fetch('prompt_tokens') >= 256 }
[qwen, gpt2].each do |ref|
  raise 'unexpected tolerance' unless ref.fetch('atol') == 0.001 && ref.fetch('rtol') == 0.0001
  raise 'acceptance violation' unless ref.fetch('logit_cases').all? { |r| r.fetch('violations') == 0 }
end
raise 'security check missing' unless qwen.fetch('chat_literal_control_injection').fetch('passed')
raise 'seed check missing' unless qwen.fetch('sampling').fetch('repeated_and_uncached_equal')
raise 'chat integration missing' unless qwen.fetch('multi_turn_reset_streaming')
raise 'streaming check missing' unless qwen.fetch('streaming_first_byte_before_exit')
raise 'Qwen stop IDs not verified' unless qwen.fetch('chat_eos_ids_verified') == [151643, 151645]
raise 'missing performance cases' unless metadata.fetch('cases').length == 5
files = metadata.fetch('cases').to_h do |row|
  data = read_json(File.join(output, row.fetch('file')))
  raise 'hardware provenance mismatch' unless data.fetch('hardware') == metadata.fetch('hardware')
  samples = data.fetch('raw').fetch('samples')
  raise 'wrong repeat count or output length' unless samples.length == 3 && samples.all? { |s| s.fetch('generated_ids').length == data.fetch('output_tokens') }
  [row.fetch('name'), data]
end
%w[short long].each do |size|
  uncached = files.fetch("gpt2-#{size}-uncached")
  cached = files.fetch("gpt2-#{size}-cached")
  raise 'different cache workloads' unless uncached.fetch('raw').fetch('prompt_ids') == cached.fetch('raw').fetch('prompt_ids')
  raise 'cache changed output' unless uncached.fetch('raw').fetch('samples').map { |s| s.fetch('generated_ids') } ==
                                   cached.fetch('raw').fetch('samples').map { |s| s.fetch('generated_ids') }
end
warning_count = %w[release-build.txt release-configure.txt].sum { |name| File.read(File.join(output, name)).scan(/warning:/i).length }
raise 'Release warnings present' unless warning_count == 0
verification = File.read(File.join(output, 'verification.txt'))
raise 'full test command did not complete all CTest groups' unless verification.scan('100% tests passed').length == 3
raise 'sanitizer report found' if verification.match?(/ERROR: AddressSanitizer|runtime error:/)
# CTest saves successful test stdout here even when its console output is terse.
%w[release reference sanitize].each do |preset|
  source = "build/#{preset}/Testing/Temporary/LastTest.log"
  normalized = File.read(source).gsub(Dir.pwd + '/', '').gsub(Dir.pwd, '.')
  File.write(File.join(output, "#{preset}-tests.txt"), normalized)
end
Dir[File.join(output, '*')].each do |path|
  next unless File.file?(path) && !path.end_with?('.png')
  raise "absolute user path in #{path}" if File.read(path).include?('/Users/')
end
native_checks = File.read(File.join(output, 'release-tests.txt')).scan(/(\d+) (?:component|Qwen\/cache\/sampling) checks passed/).flatten.map(&:to_i).sum
raise 'native checks not recorded' unless native_checks > 0
summary = {test_command: 'bash tools/test_all.sh', ctest_groups_passed: 3, native_checks_passed: native_checks, release_compiler_warnings: warning_count,
  qwen_compared_logits: qwen.fetch('total_compared_logits'), qwen_max_abs_error: qwen.fetch('max_abs_error'),
  qwen_tokenizer_cases: qwen.fetch('tokenizer_cases'), qwen_plain_text_cases: qwen.fetch('plain_text_cases'),
  qwen_logit_prompts: qwen.fetch('logit_cases').map { |r| r.fetch('prompt_tokens') },
  qwen_max_tolerance_fraction: qwen.fetch('logit_cases').map { |r| r.fetch('max_tolerance_fraction') }.max,
  gpt2_compared_logits: gpt2.fetch('total_compared_logits'), gpt2_max_abs_error: gpt2.fetch('max_abs_error'),
  cached_output_matches_uncached: true,
  speedup_overall: %w[short long].to_h { |size| [size, files.fetch("gpt2-#{size}-cached").fetch('summary').fetch('median_tokens_per_second') /
                                                    files.fetch("gpt2-#{size}-uncached").fetch('summary').fetch('median_tokens_per_second')] },
  performance: metadata.fetch('cases')}
File.write(File.join(output, 'summary.json'), JSON.pretty_generate(summary) + "\n")
lines = [
  '| Model / mode | Prompt / output tokens | Overall tokens/s | First token (ms) | Decode tokens/s | Peak RSS (MiB) |',
  '| --- | ---: | ---: | ---: | ---: | ---: |'
]
metadata.fetch('cases').each do |row|
  s = row.fetch('summary')
  lines << format('| %s | %d / %d | %.2f | %.2f | %.2f | %.1f |', row.fetch('name'), row.fetch('prompt_tokens'), row.fetch('output_tokens'),
    s.fetch('median_tokens_per_second'), s.fetch('median_first_token_ms'), s.fetch('median_decode_tokens_per_second'), s.fetch('peak_rss_bytes') / 1048576.0)
end
lines << ''
lines << format('Qwen: %d compared logits, maximum absolute error %.9g; %d normal and %d plain-text tokenizer cases.',
  summary[:qwen_compared_logits], summary[:qwen_max_abs_error], summary[:qwen_tokenizer_cases], summary[:qwen_plain_text_cases])
lines << format('GPT-2 cached/uncached overall speed ratios: short %.2fx, long %.2fx.', summary[:speedup_overall]['short'], summary[:speedup_overall]['long'])
File.write(File.join(output, 'summary.md'), lines.join("\n") + "\n")
puts lines
