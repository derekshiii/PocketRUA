"""Block-boundary visual folding for the native RuaHarness conversation."""

from __future__ import annotations


def _find_subsequence(haystack, needle, start=0):
    """Return the first exact token-sequence match at or after start."""
    if not needle:
        return start
    prefix = [0] * len(needle)
    matched = 0
    for i in range(1, len(needle)):
        while matched and needle[i] != needle[matched]:
            matched = prefix[matched - 1]
        if needle[i] == needle[matched]:
            matched += 1
        prefix[i] = matched
    matched = 0
    for i in range(start, len(haystack)):
        while matched and haystack[i] != needle[matched]:
            matched = prefix[matched - 1]
        if haystack[i] == needle[matched]:
            matched += 1
        if matched == len(needle):
            return i - len(needle) + 1
    return -1


def fold_visual_messages(messages, *, limit=14, keep=12, pinned=2):
    """Keep the initial pictures and the newest ones; replace older images with text receipts."""
    positions = [(i, j) for i, message in enumerate(messages)
                 if isinstance(message.get("content"), list)
                 for j, block in enumerate(message["content"]) if block.get("type") == "image"]
    if len(positions) <= limit:
        return list(messages), False
    drop = set(positions[pinned:len(positions) - (keep - pinned)])
    folded = []
    for i, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            folded.append(message)
            continue
        blocks = []
        for j, block in enumerate(content):
            if (i, j) in drop:
                blocks.append({"type": "text", "text": "[older picture omitted; see the execution receipts above]"})
            else:
                blocks.append(block)
        folded.append({**message, "content": blocks})
    return folded, True


def slide_visual_messages(messages, *, limit=12, pinned=2):
    """Drop exactly one oldest unpinned image per turn once the window is too large."""
    positions = [(i, j) for i, message in enumerate(messages)
                 if isinstance(message.get("content"), list)
                 for j, block in enumerate(message["content"]) if block.get("type") == "image"]
    if len(positions) <= limit:
        return list(messages), False
    drop = positions[pinned]
    folded = []
    for i, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            folded.append(message)
            continue
        blocks = [block for j, block in enumerate(content) if (i, j) != drop]
        folded.append({**message, "content": blocks})
    return folded, True


def generated_fragment_count(mask):
    return sum(1 for i, generated in enumerate(mask) if generated and (i == 0 or not mask[i - 1]))


def preserve_generated_fragments(old_ids, old_mask, rendered_ids, sentinels, im_end_id):
    """Replace marked assistant bodies with the exact original generated tokens."""
    fragments = []
    start = None
    for i, generated in enumerate([*old_mask, 0]):
        if generated and start is None:
            start = i
        elif not generated and start is not None:
            fragments.append(old_ids[start:i])
            start = None
    if not fragments:
        return rendered_ids
    if len(fragments) != len(sentinels):
        raise ValueError("Visual folding assistant metadata is inconsistent")

    result = []
    cursor = 0
    for fragment, sentinel in zip(fragments, sentinels):
        body = _find_subsequence(rendered_ids, sentinel, cursor)
        if body < 0:
            raise ValueError("Visual folding could not locate an assistant message")
        footer = rendered_ids.index(im_end_id, body + len(sentinel))
        result.extend(rendered_ids[cursor:body])
        result.extend(fragment)
        cursor = footer + 1
    result.extend(rendered_ids[cursor:])
    return result


def realign_indices(old_ids, old_mask, new_ids):
    """Map each generated assistant fragment into the rewritten prompt exactly."""
    if old_ids == new_ids:
        return list(old_mask), list(range(len(new_ids)))
    mask = [0] * len(new_ids)
    sources = [-1] * len(new_ids)
    cursor = 0
    start = None
    for i, generated in enumerate([*old_mask, 0]):
        if generated and start is None:
            start = i
        elif not generated and start is not None:
            fragment = old_ids[start:i]
            found = _find_subsequence(new_ids, fragment, cursor)
            if found < 0:
                raise ValueError("Visual folding would remove model-generated tokens")
            mask[found:found + len(fragment)] = [1] * len(fragment)
            sources[found:found + len(fragment)] = range(start, i)
            cursor = found + len(fragment)
            start = None
    return mask, sources


def realign_tokens(old_ids, old_mask, new_ids):
    """Map response metadata through a context-only rewrite; never silently drop generated tokens."""
    return realign_indices(old_ids, old_mask, new_ids)[0]
