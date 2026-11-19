#!/usr/bin/env ruby
require 'json'
require 'digest'
require 'open3'
require 'fileutils'
require 'pathname'

out = ARGV.fetch(0)
raise 'output must be repo-relative' if Pathname.new(out).absolute? || out.split('/').include?('..')
FileUtils.mkdir_p(out)
def save(path, data)
  File.write(path, JSON.pretty_generate(data) + "\n")
end
def tokenize(model, *input)
  text, err, status = Open3.capture3('build/release/llm', 'tokenize', '--model', model, *input)
  raise err unless status.success?
  JSON.parse(text)
end
corpus = JSON.parse(File.read('bench/data/wikitext-2.json'))
sample = File.read('bench/data/wikitext-2-sample.txt')
raise 'corpus checksum mismatch' unless Digest::SHA256.hexdigest(sample) == corpus.fetch('sample_sha256')
previous = nil
[['small', 'models/qwen2.5-0.5b-instruct'], ['big', 'models/qwen2.5-7b-instruct']].each do |label, model|
  ids = tokenize(model, '--prompt', sample, '--special', 'false').fetch('ids').first(2048)
  raise 'corpus too short' unless ids.size == 2048
  raise 'models tokenize the corpus differently' if previous && previous != ids
  previous = ids
  save(File.join(out, "#{label}-ppl-ids.json"), ids.each_slice(256).to_a)
end
%w[short long].each do |name|
  source = "bench/results/milestone3/qwen-#{name}-prompt.json"
  ids = JSON.parse(File.read(source))
  decoded = tokenize('models/qwen2.5-0.5b-instruct', '--ids', source).fetch('decoded')
  if name == 'long'
    # M3 repeats already-tokenized segments. Their joined boundary is not a
    # canonical BPE encoding. Tokenize the full text for the CLI-only baseline.
    text = 'The engine stores attention keys and values for earlier tokens. This avoids recomputing their projections when a new token arrives. ' * 30
    ids = tokenize('models/qwen2.5-0.5b-instruct', '--prompt', text).fetch('ids').first(512)
    temporary = File.join(out, 'long-ids.json')
    save(temporary, ids)
    decoded = tokenize('models/qwen2.5-0.5b-instruct', '--ids', temporary).fetch('decoded')
  end
  %w[models/qwen2.5-0.5b-instruct models/qwen2.5-7b-instruct].each do |model|
    raise 'prompt text round trip differs' unless tokenize(model, '--prompt', decoded).fetch('ids') == ids
  end
  save(File.join(out, "#{name}-ids.json"), ids)
  File.write(File.join(out, "#{name}-prompt.txt"), decoded)
end
corpus['tokens'] = 2048
corpus['window_tokens'] = 256
corpus['windows'] = 8
corpus['scored_targets'] = 8 * 255
corpus['policy'] = 'first 2048 tokens, no BOS; independent nonoverlapping 256-token windows; score 255 next-token targets per window; full vocabulary'
corpus['files'] = Dir[File.join(out, '*-ids.json'), File.join(out, '*-prompt.txt')].sort.to_h { |p| [p, Digest::SHA256.file(p).hexdigest] }
save(File.join(out, 'corpus.json'), corpus)
