"""Text subset of mistral-common InstructTokenizerV15 and incremental output."""

import sys
import codecs
import json
import secrets
import string
from typing import NamedTuple
from itertools import groupby


class Invalid(ValueError):
    """Only constant, client-safe messages belong here."""


class EngineError(RuntimeError):
    pass


def require(condition, message='invalid chat request'):
    if not condition:
        raise Invalid(message)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def function(item):
    require(isinstance(item, dict) and item.get('type', 'function') == 'function')
    fn = item.get('function')
    require(isinstance(fn, dict) and isinstance(fn.get('name'), str) and fn['name'].strip())
    return fn


def default_if_null(obj, key, default):
    value = obj.get(key)
    return default if value is None else value


class ToolPolicy(NamedTuple):
    names: frozenset
    parallel: bool


def tool_policy(request):
    tools = tools_for(request)
    if not tools:
        return False
    return ToolPolicy(frozenset(t['function']['name'] for t in tools),
                      default_if_null(request, 'parallel_tool_calls', True))


def tools_for(request):
    require(type(default_if_null(request, 'parallel_tool_calls', True)) is bool,
            'invalid parallel_tool_calls')
    choice = default_if_null(request, 'tool_choice', 'auto')
    require(choice in ('auto', 'none'), 'only auto and none tool_choice are supported')
    tools = default_if_null(request, 'tools', [])
    require(isinstance(tools, list))
    result = []
    names = set()
    for tool in tools:
        fn = function(tool)
        require(default_if_null(fn, 'strict', False) is False, 'strict tools are unsupported')
        require(fn['name'] not in names, 'duplicate tool name')
        names.add(fn['name'])
        description = default_if_null(fn, 'description', '')
        parameters = default_if_null(fn, 'parameters', {})
        require(isinstance(description, str) and isinstance(parameters, dict))
        result.append({'type': 'function', 'function': {
            'name': fn['name'], 'description': description, 'parameters': parameters}})
    return result if choice == 'auto' else []


def chunks(message, assistant, vision=False):
    for key in ('reasoning_content', 'reasoning'):
        require(message.get(key) is None or (assistant and isinstance(message[key], str)))
    require(assistant or message.get('tool_calls') is None, 'tool calls require assistant role')
    reasoning = message.get('reasoning_content')
    if reasoning is None:
        reasoning = message.get('reasoning')
    elif message.get('reasoning') is not None:
        require(reasoning == message['reasoning'], 'conflicting reasoning fields')
    if reasoning:
        require(assistant and isinstance(reasoning, str))
        yield 'thinking', reasoning
    content = message.get('content')
    if content is None and assistant:
        return
    if isinstance(content, str):
        yield 'text', content
        return
    require(isinstance(content, list))
    for part in content:
        require(isinstance(part, dict))
        kind = part.get('type')
        if vision and kind == 'image_url':
            yield kind, part.get(kind)
            continue
        require(kind == 'text' or (assistant and not reasoning and kind == 'thinking'),
                'unsupported content part; text only')
        require(isinstance(part.get(kind), str))
        if kind == 'thinking':
            closed = part.get('closed', True)
            require(type(closed) is bool, 'invalid thinking.closed')
            yield 'thinking' if closed else 'open_thinking', part[kind]
        else:
            yield kind, part[kind]


def assistant_chunks(batch, prefix):
    # V15 coalesces adjacent text *before* BPE. A thinking block breaks
    # the run, so a message boundary next to it needs no extra newlines.
    parts = []
    plain = True
    for message in batch:
        separate = bool(parts)
        for kind, value in chunks(message, True):
            if kind != 'text':
                plain = False
                if parts:
                    yield 'text', ''.join(parts)
                    parts.clear()
                yield kind, value
                separate = False
            elif value:
                if separate:
                    parts.append('\n\n')
                    separate = False
                parts.append(value)
    if parts:
        value = ''.join(parts)
        yield 'text', value.rstrip(' ') if prefix and plain else value


def render(tok, request, ctx, images=None):
    messages = request.get('messages')
    require(isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages))
    continuing = request.get('continue_final_message', False)
    generation = request.get('add_generation_prompt', False)
    require(type(continuing) is bool and type(generation) is bool, 'invalid generation options')
    for i, message in enumerate(messages):
        prefix = message.get('prefix', False)
        require(type(prefix) is bool and (not prefix or i == len(messages) - 1), 'invalid assistant prefix')
        continuing |= prefix
    require(not continuing or messages[-1].get('role') == 'assistant', 'expected final assistant prefix')
    require(not generation or messages[-1].get('role') != 'assistant', 'unexpected final assistant message')
    effort = request.get('reasoning_effort')          # deploy patch 22/12 effort-normalize
    if isinstance(effort, str):
        effort = effort.lower().strip()
    if effort not in ('low', 'high', 'max'):
        effort = 'low' if effort in ('none', 'minimal', 'off', 'false') else 'high'
    tools = tools_for(request)
    ids = [tok.bos]

    def text(value):
        block_ids = tok.encode_block(value, max(1, ctx - len(ids)))
        if block_ids:
            ids.extend(block_ids)
            require(len(ids) < ctx, 'context length exceeded')

    def block(tag, value):
        ids.append(tok.special[f'[{tag}]'])
        text(value)
        ids.append(tok.special[f'[/{tag}]'])

    first = True
    pending = []
    for role, group in groupby(messages, key=lambda m: m.get('role')):
        batch = list(group)
        if role == 'tool':
            results = {}
            for m in batch:
                key = m.get('tool_call_id') or m.get('call_id')
                require(isinstance(key, str) and key not in results, 'invalid tool result id')
                results[key] = m
            require(set(pending) == results.keys(), 'tool results do not match tool calls')
            for key in pending:
                block('TOOL_RESULTS', ''.join(v for _, v in chunks(results[key], False)))
            pending.clear()
            continue
        require(not pending, 'missing tool results')
        if role in ('system', 'developer'):
            for m in batch:
                block('SYSTEM_PROMPT', ''.join(v for _, v in chunks(m, False)))
        elif role == 'user':
            if first:
                if tools:
                    block('AVAILABLE_TOOLS', dumps(tools))
                block('MODEL_SETTINGS', dumps({'reasoning_effort': effort}))
                first = False
            ids.append(tok.special['[INST]'])
            parts = []
            for m in batch:
                turn = [(k, v) for k, v in chunks(m, False, images is not None) if k != 'text' or v]
                if turn and parts:
                    parts.append(('text', '\n\n'))
                parts.extend(turn)
            for kind, values in groupby(parts, key=lambda p: p[0]):
                if kind == 'text':
                    text(''.join(v for _, v in values))
                else:
                    from .vision import parse
                    for _, value in values:
                        ids.extend(parse(value, len(ids), images))
                        require(len(ids) < ctx, 'context length exceeded')
            ids.append(tok.special['[/INST]'])
        elif role == 'assistant':
            prefix = continuing and batch[-1] is messages[-1]
            calls = []
            start = len(ids)
            for kind, value in assistant_chunks(batch, prefix):
                if kind == 'text':
                    text(value)
                else:
                    ids.append(tok.special['[THINK]'])
                    text(value)
                    if kind == 'thinking':
                        ids.append(tok.special['[/THINK]'])
            for m in batch:
                entries = m.get('tool_calls')
                if entries is None:
                    entries = []
                require(isinstance(entries, list))
                calls.extend(entries)
            if not calls and len(ids) == start:
                text(' ')   # deploy patch 2026-12-22: Copilot/Hermes resend blank assistant
                             # turns after aborts or reasoning-only replies (empty content);
                             # render a one-space turn instead of failing the whole batch 400
            for call in calls:
                fn = function(call)
                key = call.get('id')
                require(isinstance(key, str) and key and key not in pending, 'invalid tool call id')
                pending.append(key)
                # Deliberately keep raw argument strings rather than reformat JSON.
                # Preserve the generated prefix, even when the harness is feeding
                # back an argument error so the model can correct its next call.
                args = fn.get('arguments')
                require(isinstance(args, (dict, str)), 'expected tool arguments')
                ids.append(tok.special['[TOOL_CALLS]'])
                text(fn['name'])
                ids.append(tok.special['[ARGS]'])
                text(args if isinstance(args, str) else dumps(args))
            if not prefix:
                ids.append(tok.eos)
        else:
            raise Invalid('unsupported message role')
    require(not first and not pending, 'expected user message and completed tool results')
    require(len(ids) < ctx, 'context length exceeded')
    return ids


class Output:
    """Interpret control IDs only. Never scan decoded user-visible text for tags."""
    def __init__(self, tok, stops, allow_tools=True, prompt=()):
        self.tok = tok
        self.decoder = codecs.getincrementaldecoder('utf8')('replace')
        # Only an unterminated assistant prefix can end inside [THINK].
        last_control = next((t for t in reversed(prompt) if t < tok.count), None)
        self.mode = 'reasoning' if last_control == tok.special['[THINK]'] else 'content'
        self.allow_tools = allow_tools
        self.stops = stops
        self.stopped = False
        self.held = ''
        self.done = False
        self.name = ''
        self.index = -1
        self.reasoning_tokens = 0
        self.reasoning_tail = []
        self.content_prefix = []
        self.has_content = False
        self._all = ''
        self._cut = None
        self._last_guard = 0

    def _emit(self, value, final=False):
        deltas = self._emit_raw(value, final)
        if self._cut is not None or deltas:
            deltas = self._guard(deltas)
        return deltas

    def _guard(self, deltas):
        # Deploy 2026-12-21: native engine samples without any repetition penalty
        # (protocol has no such field). Cut a visible periodic loop (3 identical
        # blocks >=12 chars at the rolling tail) and end the turn cleanly.
        out = []
        for d in deltas:
            keep = {}
            for key in ('content', 'reasoning_content'):
                text = d.get(key)
                if not isinstance(text, str):
                    continue
                start = len(self._all)
                self._all += text
                if self._cut is None and len(self._all) - self._last_guard >= 8:
                    self._last_guard = len(self._all)
                    tail = self._all[-600:]
                    for L in range(12, 201):
                        if len(tail) >= 3 * L and tail[-3 * L:-2 * L] == tail[-2 * L:-L] == tail[-L:]:
                            self._cut = start + (len(text) if start >= self._cut else 0) if False else len(self._all) - 2 * L
                            print('[STREAM] repeat guard: cut at %d chars, loop %r'
                                  % (self._cut, tail[-L:][:48]), file=sys.stderr, flush=True)
                            self.done = self.stopped = True
                            break
                if self._cut is None:
                    keep[key] = text
                elif start < self._cut:
                    keep[key] = text[:self._cut - start]
            if key_extra := [k for k in d if k not in ('content', 'reasoning_content', 'reasoning')]:
                for k in key_extra:
                    keep[k] = d[k]
            elif 'reasoning' in d and 'reasoning_content' in keep:
                keep['reasoning'] = keep['reasoning_content']
            if keep:
                out.append(keep)
        return out

    def _emit_raw(self, value, final=False):
        if self.stops:
            value = self.held + value
            self.held = ''
            pos = min((value.find(s) for s in self.stops if s in value), default=-1)
            if pos >= 0:
                value = value[:pos]
                self.done = self.stopped = True
            elif not final:
                keep = max((i for s in self.stops for i in range(1, min(len(value) + 1, len(s)))
                            if value.endswith(s[:i])), default=0)
                if keep:
                    self.held = value[-keep:]
                    value = value[:-keep]
        if self.mode == 'name':
            self.name += value
            return []
        if self.mode == 'args':
            return [{'tool_calls': [{'index': self.index, 'function': {'arguments': value}}]}] if value else []
        # Match stops before deferring whitespace. Never trim argument
        # fragments or indentation/trailing newlines in standalone code.
        if self.mode == 'reasoning':
            text = value.rstrip()
            tail = value[len(text):]
            if text and self.reasoning_tail:
                text = ''.join(self.reasoning_tail) + text
                self.reasoning_tail.clear()
            if tail:
                self.reasoning_tail.append(tail)
            deltas = [{'reasoning_content': text, 'reasoning': text}] if text else []
        else:
            if self.allow_tools and not self.has_content and value:
                if value.isspace():
                    self.content_prefix.append(value)
                    value = ''
                else:
                    self.has_content = True
                    value = ''.join(self.content_prefix) + value
                    self.content_prefix.clear()
            deltas = [{'content': value}] if value else []
        if self.stopped:
            deltas.extend(self._flush_whitespace())
        return deltas

    def _flush_whitespace(self):
        deltas = []
        if self.content_prefix:
            deltas.append({'content': ''.join(self.content_prefix)})
            self.content_prefix.clear()
        if self.reasoning_tail:
            text = ''.join(self.reasoning_tail)
            deltas.append({'reasoning_content': text, 'reasoning': text})
            self.reasoning_tail.clear()
        return deltas

    def _begin_args(self):
        if not self.name.strip() or (isinstance(self.allow_tools, ToolPolicy) and
                                     self.name.strip() not in self.allow_tools.names):
            # Deploy fix 2026-12-21: hallucinated/unadvertised tool name must NOT 502 the whole
            # request (Copilot agent lost 148 valid streamed tokens). End the turn as visible
            # text; stream integrity is safe because no tool_call delta was ever emitted.
            print('[STREAM] tolerated unadvertised tool name %r' % self.name.strip()[:40],
                  file=sys.stderr, flush=True)
            shown = ('[' + self.name.strip() + ']') if self.name.strip() else '[tool]'
            self.name = ''
            self.mode = 'content'
            self.done = self.stopped = True
            deltas = self._flush_whitespace()
            deltas.append({'content': ' ' + shown})
            return deltas
        self.mode = 'args'
        self.index += 1
        identity = ''.join(secrets.choice(string.ascii_letters + string.digits) for _ in range(9))
        return {'tool_calls': [{'index': self.index, 'type': 'function', 'id': identity,
                                'function': {'name': self.name.strip(), 'arguments': ''}}]}

    def finish(self):
        # Length cutoff: the final text or thinking prefix may be resumed.
        return [*self._emit(self.decoder.decode(b'', final=True), final=True), *self._flush_whitespace()]

    def feed(self, token):
        if not 0 <= token < len(self.tok.raw):
            raise EngineError()
        if token >= self.tok.count:
            self.reasoning_tokens += self.mode == 'reasoning'
            value = self.decoder.decode(self.tok.raw[token])
            # Mistral also accepts name{...} without [ARGS]. The opening
            # brace may share a token with either the name or JSON bytes.
            if self.mode == 'name' and '{' in value:
                name, _, args = value.partition('{')
                self._emit(name, final=True)
                if self.done:
                    return []
                start = self._begin_args()
                return ([start] if isinstance(start, dict) else start) + ([] if self.done
                        else self._emit('{' + args))
            return self._emit(value)
        special = self.tok.special
        deltas = self._emit(self.decoder.decode(b'', final=True), final=True)
        self.decoder.reset()
        if token == self.tok.eos and self.mode == 'name':
            print('[STREAM] tolerated eos inside tool name', file=sys.stderr, flush=True)
            self.mode = 'content'
            self.done = self.stopped = True
        if token in (self.tok.eos, special['[/THINK]'], special['[TOOL_CALLS]']):
            self.reasoning_tail.clear()
        if token == self.tok.eos:
            deltas.extend(self._flush_whitespace())
        if self.done or token == self.tok.eos:
            self.done = True
        elif token == special['[THINK]'] and self.mode in ('content', 'reasoning'):
            self.mode = 'reasoning'
        elif token == special['[/THINK]'] and self.mode in ('content', 'reasoning'):
            self.mode = 'content'
        elif token == special['[TOOL_CALLS]'] and self.mode in ('content', 'reasoning', 'args'):
            if not self.allow_tools:
                self.done = self.stopped = True
            elif self.index >= 0 and isinstance(self.allow_tools, ToolPolicy) and not self.allow_tools.parallel:
                self.done = True
            else:
                self.content_prefix.clear()
                self.mode = 'name'
                self.name = ''
        elif token == special['[ARGS]'] and self.mode == 'name':
            start = self._begin_args()
            if isinstance(start, dict):
                deltas.append(start)
            else:
                deltas.extend(start)
        else:
            print('[STREAM] tolerated unexpected special token %d; ending turn' % token,
                  file=sys.stderr, flush=True)
            self.done = self.stopped = True
        return deltas
