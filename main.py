import asyncio
import copy
import re

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register

SUMMARY_PREFIX = "【前情摘要（系统自动整理，非用户发言）】"
ACK_TEXT = "收到，前情我已接上。"
_CJK_RE = re.compile(r"[\u2e80-\u9fff\uff00-\uffef]")
_SYS_REMINDER_RE = re.compile(r"<system_reminder>.*?</system_reminder>", re.S)


def message_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text":
                out.append(str(p.get("text", "")))
        return "".join(out)
    return ""


def estimate_tokens(contexts: list) -> float:
    total = 0.0
    for m in contexts:
        if not isinstance(m, dict):
            continue
        t = message_text(m)
        cjk = len(_CJK_RE.findall(t))
        total += cjk + (len(t) - cjk) * 0.25 + 4
        c = m.get("content")
        if isinstance(c, list):
            imgs = sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_url")
            total += imgs * 1200
        if m.get("tool_calls"):
            total += 60
    return total


def _part_bytes(p: dict) -> int:
    u = p.get("image_url")
    url = u.get("url", "") if isinstance(u, dict) else str(u or "")
    return len(url.encode("utf-8"))


def prune_images(contexts: list, keep_images: int, max_bytes: int, placeholder: str):
    ctxs = copy.deepcopy(contexts)
    positions = []
    for mi, m in enumerate(ctxs):
        content = m.get("content")
        if isinstance(content, list):
            for pi, p in enumerate(content):
                if isinstance(p, dict) and p.get("type") == "image_url":
                    positions.append((mi, pi, _part_bytes(p)))

    keep_set = set()
    kept_bytes = 0
    if keep_images > 0 and max_bytes > 0:
        for idx in range(len(positions) - 1, -1, -1):
            mi, pi, size = positions[idx]
            if len(keep_set) >= keep_images:
                break
            if kept_bytes + size <= max_bytes:
                keep_set.add((mi, pi))
                kept_bytes += size

    dropped = 0
    freed = 0
    for mi, pi, size in positions:
        if (mi, pi) not in keep_set:
            content = ctxs[mi]["content"]
            content[pi] = {"type": "text", "text": placeholder}
            dropped += 1
            freed += size
    return ctxs, dropped, freed


def split_sections(contexts: list):
    prefix = []
    i = 0
    n = len(contexts)
    while i < n and isinstance(contexts[i], dict) and contexts[i].get("role") == "system":
        prefix.append(contexts[i])
        i += 1

    prev_summary_pair = None
    prev_summary_text = ""
    if (
        i < n
        and isinstance(contexts[i], dict)
        and contexts[i].get("role") == "user"
        and message_text(contexts[i]).startswith(SUMMARY_PREFIX)
    ):
        u = contexts[i]
        prev_summary_text = message_text(u)[len(SUMMARY_PREFIX):].strip()
        pair = [u]
        i += 1
        if i < n and isinstance(contexts[i], dict) and contexts[i].get("role") == "assistant":
            pair.append(contexts[i])
            i += 1
        prev_summary_pair = pair

    groups = []
    for m in contexts[i:]:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user" or not groups:
            groups.append([m])
        else:
            groups[-1].append(m)
    return prefix, prev_summary_pair, prev_summary_text, groups


def _clean_for_summary(text: str) -> str:
    return _SYS_REMINDER_RE.sub("", text).replace("\n\n", "\n").strip()


def build_summary_input(groups: list, max_chars: int):
    role_label = {"user": "用户", "assistant": "助手", "tool": "工具结果"}
    selected = []
    lines = []
    used = 0
    for g in groups:
        g_lines = []
        g_len = 0
        for m in g:
            t = _clean_for_summary(message_text(m))
            if not t:
                continue
            line = f"{role_label.get(m.get('role'), m.get('role', ''))}: {t}"
            g_lines.append(line)
            g_len += len(line) + 1
        if not g_lines:
            selected.append(g)
            continue
        if selected and used + g_len > max_chars:
            break
        if not selected and used + g_len > max_chars:
            joined = "\n".join(g_lines)[:max_chars]
            lines.append(joined + "\n[本组内容过长，仅取前段]")
            used = max_chars
            selected.append(g)
            break
        lines.extend(g_lines)
        used += g_len
        selected.append(g)
    return selected, "\n".join(lines)


@register(
    "context_steward",
    "lccxxde",
    "自动精简历史图片并滚动压缩超长上下文，保留近期原话与短期记忆",
    "1.0.0",
)
class ContextSteward(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.context = context
        self.config = config or {}

    def _cfg(self, key: str, default):
        cfg = self.config if isinstance(self.config, dict) else {}
        val = cfg.get(key, default)
        return default if val is None else val

    async def _resolve_summary_provider(self, umo: str):
        pid = str(self._cfg("summary_provider_id", "") or "").strip()
        if pid:
            try:
                p = self.context.get_provider_by_id(pid)
                if p is not None:
                    return p
                logger.warning(f"[context_steward] 未找到指定的摘要模型 provider_id={pid}，回退跟随当前会话模型")
            except Exception as e:
                logger.warning(f"[context_steward] 获取指定摘要模型失败（{pid}）: {e}，回退跟随当前会话模型")
        try:
            p = self.context.get_using_provider(umo)
            if p is not None:
                return p
        except Exception:
            pass
        try:
            if hasattr(self.context, "get_using_provider_async"):
                return await self.context.get_using_provider_async(umo)
        except Exception as e:
            logger.warning(f"[context_steward] get_using_provider_async 失败: {e}")
        return None

    async def _summarize(self, prev_summary: str, transcript: str, umo: str) -> str:
        provider = await self._resolve_summary_provider(umo)
        if provider is None:
            raise RuntimeError("没有可用的摘要模型 provider")
        max_chars = int(self._cfg("summary_max_chars", 1500))
        parts = []
        if prev_summary:
            parts.append(f"此前的旧对话摘要：\n{prev_summary}")
        parts.append(f"新整理出的对话片段：\n{transcript}")
        parts.append(
            "请把以上内容合并整理成一份中文前情摘要，供后续对话无缝接续。"
            "必须保留：用户明确的要求/偏好/雷点、称呼或关系上的变化、未完成的约定与待办、"
            "提到的重要事实（日期、日程、作品名、计划、身体状况等）以及主要讨论脉络与结论；"
            "删掉客套话、重复寒暄和无关细节，不要编造原文没有的内容。"
            f"总长度控制在 {max_chars} 字以内，直接输出摘要正文，不要加标题或分点说明。"
        )
        sys_prompt = "你是上下文整理助手，负责把多段对话历史合并成简洁、准确、不断片的前情摘要。"
        timeout_s = max(5, int(self._cfg("summary_timeout_seconds", 60)))
        resp = await asyncio.wait_for(
            provider.text_chat(
                prompt="\n\n".join(parts),
                system_prompt=sys_prompt,
                request_max_retries=1,
            ),
            timeout=timeout_s,
        )
        text = (getattr(resp, "completion_text", "") or "").strip()
        if not text:
            raise RuntimeError("摘要模型返回为空")
        return text

    @filter.on_llm_request(priority=10)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self._cfg("enabled", True) or not isinstance(req.contexts, list) or not req.contexts:
            return

        umo = getattr(event, "unified_msg_origin", "") or ""
        whitelist = self._cfg("umo_whitelist", []) or []
        if isinstance(whitelist, str):
            whitelist = [x.strip() for x in whitelist.split(",") if x.strip()]
        if whitelist and umo not in whitelist:
            return
        is_group = ":GroupMessage:" in umo
        if is_group and not self._cfg("enable_group", True):
            return
        if not is_group and not self._cfg("enable_private", True):
            return

        keep_imgs = int(self._cfg("keep_recent_images", 3))
        max_img_bytes = int(float(self._cfg("max_kept_image_mb", 2.0)) * 1024 * 1024)
        placeholder = str(self._cfg("image_placeholder", "[历史图片]") or "[历史图片]")

        ctxs, dropped_imgs, freed_bytes = prune_images(req.contexts, keep_imgs, max_img_bytes, placeholder)
        est_before = estimate_tokens(ctxs)
        threshold = int(self._cfg("max_context_tokens_est", 48000))

        if est_before <= threshold:
            req.contexts = ctxs
            if dropped_imgs:
                logger.info(
                    f"[context_steward] 本次请求精简历史图片 {dropped_imgs} 张（约释放 {freed_bytes / 1048576:.2f} MiB base64），"
                    f"估算上下文 {est_before:.0f} tokens，未触发对话折叠"
                )
            return

        prefix, prev_pair, prev_summary, groups = split_sections(ctxs)
        keep_turns = max(1, int(self._cfg("keep_recent_turns", 20)))
        fold_pool = groups[:-keep_turns] if len(groups) > keep_turns else []

        if not fold_pool:
            req.contexts = ctxs
            logger.info(
                f"[context_steward] 估算上下文 {est_before:.0f} tokens 超过阈值 {threshold}，"
                f"但近期保留组已达 {len(groups)} 组（阈值 {keep_turns}），仅做图片精简不做对话截断"
            )
            return

        max_in_chars = max(2000, int(self._cfg("max_summary_input_chars", 120000)))
        fold_groups, transcript = build_summary_input(fold_pool, max_in_chars)
        if not fold_groups:
            req.contexts = ctxs
            return

        summary_pair_out = prev_pair or []
        mode_note = "直接截断旧片段"
        if self._cfg("enable_summary", True) and transcript.strip():
            try:
                summary_text = await self._summarize(prev_summary, transcript, umo)
                summary_pair_out = [
                    {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary_text}"},
                    {"role": "assistant", "content": ACK_TEXT},
                ]
                mode_note = "已生成滚动前情摘要"
            except Exception as e:
                logger.warning(
                    f"[context_steward] 摘要调用失败或超时，退回保留已有摘要并截断本批旧片段（{len(fold_groups)} 组）: {type(e).__name__}: {e}"
                )

        remaining_middle = fold_pool[len(fold_groups):]
        tail_groups = groups[-keep_turns:]
        new_contexts = list(prefix) + list(summary_pair_out)
        for g in remaining_middle + tail_groups:
            new_contexts.extend(g)

        est_after = estimate_tokens(new_contexts)
        if new_contexts and est_after > 0:
            req.contexts = new_contexts
            logger.info(
                f"[context_steward] 上下文压缩完成（{mode_note}）：折叠 {len(fold_groups)} 组旧对话，"
                f"完整保留最近 {len(tail_groups)} 组原话；本次请求估算 tokens {est_before:.0f} → {est_after:.0f}，"
                f"剔除历史图片 {dropped_imgs} 张"
            )
