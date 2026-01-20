"""
LLM Clients for Security Smell Post-Filtering

This module provides provider-agnostic interfaces and concrete clients for evaluating
GLITCH detections using multiple LLM providers (OpenAI, Ollama, Anthropic, Grok/xAI, and
OpenAI-compatible endpoints).
"""

import os
import time
import json
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

import requests

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    Anthropic = None

try:
    from xai_sdk import Client
    XAI_AVAILABLE = True
except ImportError:
    XAI_AVAILABLE = False
    Client = None

logger = logging.getLogger(__name__)


class LLMDecision(Enum):
    YES = "YES"
    NO = "NO"
    UNCLEAR = "UNCLEAR"
    ERROR = "ERROR"


@dataclass
class LLMResponse:
    decision: LLMDecision
    raw_response: str
    confidence_score: Optional[float] = None
    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    tokens_used: Optional[int] = None


class Provider(Enum):
    OPENAI = "openai"
    OPENAI_BATCH = "openai_batch"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    GROK = "grok"
    OPENAI_COMPATIBLE = "openai_compatible"


SYSTEM_PROMPT = (
    "You are an expert security analyst. Answer only YES or NO based on the provided criteria."
)


def _parse_decision_from_text(response_text: str) -> LLMDecision:
    text = (response_text or "").strip().upper()
    if text == "YES":
        return LLMDecision.YES
    if text == "NO":
        return LLMDecision.NO
    if "YES" in text and "NO" not in text:
        return LLMDecision.YES
    if "NO" in text and "YES" not in text:
        return LLMDecision.NO
    logger.warning(f"Unclear LLM response: {response_text}")
    return LLMDecision.UNCLEAR


class BaseLLMClient:
    def __init__(self):
        self.model: str = ""
        self.max_retries: int = 3
        self.retry_delay: float = 1.0
        self.requests_per_minute: int = 200
        self.last_request_time: float = 0.0

    def _enforce_rate_limit(self):
        current_time = time.time()
        elapsed = current_time - self.last_request_time
        min_interval = 60.0 / float(self.requests_per_minute)
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self.last_request_time = time.time()

    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        raise NotImplementedError

    def batch_evaluate(self, prompts: List[str], progress_callback=None) -> List[LLMResponse]:
        responses: List[LLMResponse] = []
        total = len(prompts)
        logger.info(f"Starting batch evaluation of {total} prompts")
        for i, p in enumerate(prompts):
            responses.append(self.evaluate_detection(p))
            if progress_callback:
                progress_callback(i + 1, total, responses[-1])
            if (i + 1) % 10 == 0 or (i + 1) == total:
                yes_count = sum(1 for r in responses if r.decision == LLMDecision.YES)
                no_count = sum(1 for r in responses if r.decision == LLMDecision.NO)
                err_count = sum(1 for r in responses if r.decision == LLMDecision.ERROR)
                logger.info(f"Progress: {i + 1}/{total} | YES: {yes_count}, NO: {no_count}, ERROR: {err_count}")
        return responses

    def get_statistics(self, responses: List[LLMResponse]) -> Dict:
        if not responses:
            return {}
        counts = {LLMDecision.YES: 0, LLMDecision.NO: 0, LLMDecision.UNCLEAR: 0, LLMDecision.ERROR: 0}
        total_tokens = 0
        total_time = 0.0
        success = 0
        for r in responses:
            counts[r.decision] += 1
            total_tokens += (r.tokens_used or 0)
            total_time += (r.processing_time or 0.0)
            if r.decision not in (LLMDecision.ERROR, LLMDecision.UNCLEAR):
                success += 1
        return {
            "total_requests": len(responses),
            "yes_decisions": counts[LLMDecision.YES],
            "no_decisions": counts[LLMDecision.NO],
            "unclear_decisions": counts[LLMDecision.UNCLEAR],
            "error_decisions": counts[LLMDecision.ERROR],
            "success_rate": success / len(responses),
            "total_tokens": total_tokens,
            "total_time_seconds": total_time,
            "average_time_per_request": total_time / len(responses) if responses else 0.0,
            "estimated_cost_usd": self._estimate_cost(total_tokens),
        }

    def _estimate_cost(self, total_tokens: int) -> float:
        # Default to GPT-4o mini pricing as a conservative low-cost estimate
        cost_per_1k = 0.0003
        return (total_tokens / 1000.0) * cost_per_1k


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        super().__init__()
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI library not installed. Run: pip install openai")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key")
        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        logger.info(f"Initialized OpenAI client with model: {model}")
    
    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        start = time.time()
        for attempt in range(self.max_retries):
            try:
                self._enforce_rate_limit()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    top_p=1.0,
                    frequency_penalty=0.0,
                    presence_penalty=0.0,
                )
                content = resp.choices[0].message.content.strip()
                decision = _parse_decision_from_text(content)
                tokens_used = getattr(resp, "usage", None).total_tokens if getattr(resp, "usage", None) else None
                return LLMResponse(
                    decision=decision,
                    raw_response=content,
                    processing_time=time.time() - start,
                    tokens_used=tokens_used,
                )
            except Exception as e:
                logger.warning(f"OpenAI call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    return LLMResponse(LLMDecision.ERROR, "", processing_time=time.time() - start, error_message=str(e))


class OpenAIBatchClient(BaseLLMClient):
    """OpenAI Batch API client for asynchronous processing with 50% cost savings.
    
    Uses OpenAI's Batch API to process large numbers of requests asynchronously.
    Batches complete within 24 hours (often much faster) with 50% cost discount
    and separate higher rate limits.
    
    Best for:
    - Processing hundreds/thousands of requests
    - Non-time-critical evaluations
    - Cost optimization
    
    Trade-offs:
    - Async processing (not instant results)
    - Up to 24hr completion window
    - Requires polling for completion
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini", 
                 poll_interval: int = 60, max_wait_hours: int = 24):
        super().__init__()
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI library not installed. Run: pip install openai")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key")
        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        self.poll_interval = poll_interval  # seconds between status checks
        self.max_wait_hours = max_wait_hours
        logger.info(f"Initialized OpenAI Batch client with model: {model} (poll_interval={poll_interval}s)")
    
    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        """Single request fallback - uses regular sync API."""
        logger.warning("OpenAIBatchClient.evaluate_detection() called for single request - falling back to sync API")
        # Create a temporary sync client for single requests
        sync_client = OpenAIClient(api_key=self.api_key, model=self.model)
        return sync_client.evaluate_detection(prompt, max_tokens)
    
    def batch_evaluate(self, prompts: List[str], progress_callback=None) -> List[LLMResponse]:
        """Batch evaluate using OpenAI Batch API with async processing."""
        total = len(prompts)
        logger.info(f"Starting OpenAI Batch API evaluation of {total} prompts")
        
        if total == 0:
            return []
        
        # Step 1: Create batch input file
        logger.info("Step 1/5: Creating batch input JSONL file...")
        input_file_path = self._create_batch_input_file(prompts)
        
        try:
            # Step 2: Upload file to OpenAI
            logger.info("Step 2/5: Uploading batch input file to OpenAI...")
            file_obj = self._upload_file(input_file_path)
            logger.info(f"Uploaded file: {file_obj.id}")
            
            # Step 3: Submit batch job
            logger.info("Step 3/5: Submitting batch job...")
            batch_obj = self._submit_batch(file_obj.id)
            logger.info(f"Batch created: {batch_obj.id} (status: {batch_obj.status})")
            
            # Step 4: Poll for completion
            logger.info(f"Step 4/5: Polling for completion (checking every {self.poll_interval}s)...")
            completed_batch = self._poll_batch_status(batch_obj.id, progress_callback)
            
            # Step 5: Download and parse results
            logger.info("Step 5/5: Downloading and parsing results...")
            responses = self._download_and_parse_results(completed_batch, total)
            
            logger.info(f"Batch processing complete: {len(responses)} responses retrieved")
            return responses
            
        finally:
            # Cleanup temp file
            if os.path.exists(input_file_path):
                os.remove(input_file_path)
                logger.debug(f"Cleaned up temp file: {input_file_path}")
    
    def _create_batch_input_file(self, prompts: List[str], max_tokens: int = 512) -> str:
        """Create JSONL batch input file from prompts using Responses API format."""
        import tempfile
        
        # Create temp file
        fd, filepath = tempfile.mkstemp(suffix=".jsonl", prefix="openai_batch_")
        
        with os.fdopen(fd, 'w') as f:
            for idx, prompt in enumerate(prompts):
                # Combine system and user prompts for Responses API
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                
                # Responses API format for GPT-5
                request = {
                    "custom_id": f"request-{idx}",
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": self.model,
                        "input": full_prompt,
                        "reasoning": {"effort": "minimal"},
                        "max_output_tokens": max_tokens
                    }
                }
                f.write(json.dumps(request) + "\n")
        
        logger.info(f"Created batch input file: {filepath} ({len(prompts)} requests)")
        return filepath
    
    def _upload_file(self, filepath: str):
        """Upload batch input file to OpenAI."""
        with open(filepath, "rb") as f:
            file_obj = self.client.files.create(
                file=f,
                purpose="batch"
            )
        return file_obj
    
    def _submit_batch(self, file_id: str):
        """Submit batch job to OpenAI using Responses API endpoint."""
        batch_obj = self.client.batches.create(
            input_file_id=file_id,
            endpoint="/v1/responses",
            completion_window="24h",
            metadata={
                "description": "IaC security smell detection batch",
                "client": "OpenAIBatchClient"
            }
        )
        return batch_obj
    
    def _poll_batch_status(self, batch_id: str, progress_callback=None):
        """Poll batch status until completion or timeout."""
        start_time = time.time()
        max_wait_seconds = self.max_wait_hours * 3600
        
        while True:
            batch_obj = self.client.batches.retrieve(batch_id)
            status = batch_obj.status
            
            # Log progress
            if hasattr(batch_obj, 'request_counts'):
                counts = batch_obj.request_counts
                total = counts.total if hasattr(counts, 'total') else 0
                completed = counts.completed if hasattr(counts, 'completed') else 0
                failed = counts.failed if hasattr(counts, 'failed') else 0
                logger.info(f"Batch {batch_id} status: {status} | Progress: {completed}/{total} completed, {failed} failed")
                
                # Call progress callback if provided
                if progress_callback and total > 0:
                    progress_callback(completed, total, None)
            else:
                logger.info(f"Batch {batch_id} status: {status}")
            
            # Check terminal states
            if status == "completed":
                logger.info(f"Batch completed successfully")
                return batch_obj
            elif status == "failed":
                raise RuntimeError(f"Batch {batch_id} failed")
            elif status == "expired":
                raise RuntimeError(f"Batch {batch_id} expired (did not complete within 24h)")
            elif status == "cancelled":
                raise RuntimeError(f"Batch {batch_id} was cancelled")
            elif status in ["validating", "in_progress", "finalizing"]:
                # Still processing
                elapsed = time.time() - start_time
                if elapsed > max_wait_seconds:
                    raise TimeoutError(f"Batch {batch_id} did not complete within {self.max_wait_hours} hours")
                
                # Wait before next poll
                time.sleep(self.poll_interval)
            else:
                logger.warning(f"Unknown batch status: {status}")
                time.sleep(self.poll_interval)
    
    def _download_and_parse_results(self, batch_obj, expected_count: int) -> List[LLMResponse]:
        """Download batch output file and parse results from Responses API format."""
        if not batch_obj.output_file_id:
            raise ValueError("Batch completed but no output_file_id available")
        
        # Download output file content
        file_response = self.client.files.content(batch_obj.output_file_id)
        content = file_response.text
        
        # Parse JSONL output
        results_map = {}  # custom_id -> LLMResponse
        
        for line in content.strip().split("\n"):
            if not line.strip():
                continue
            
            try:
                result = json.loads(line)
                custom_id = result.get("custom_id", "")
                
                # Extract index from custom_id (format: "request-{idx}")
                if custom_id.startswith("request-"):
                    idx = int(custom_id.split("-")[1])
                else:
                    logger.warning(f"Unexpected custom_id format: {custom_id}")
                    continue
                
                # Check for errors
                if result.get("error"):
                    error_info = result["error"]
                    results_map[idx] = LLMResponse(
                        decision=LLMDecision.ERROR,
                        raw_response="",
                        error_message=str(error_info)
                    )
                    continue
                
                # Parse successful response from Responses API format
                response_body = result.get("response", {}).get("body", {})
                if not response_body:
                    results_map[idx] = LLMResponse(
                        decision=LLMDecision.ERROR,
                        raw_response="",
                        error_message="Empty response body"
                    )
                    continue
                
                # Extract content from Responses API format
                # Try output_text first (aggregated response)
                content_text = response_body.get("output_text", "")
                
                # If output_text is a list, join it
                if isinstance(content_text, list):
                    content_text = "".join(str(x) for x in content_text)
                
                # Fallback to output array if output_text is empty
                if not content_text or not content_text.strip():
                    output_array = response_body.get("output", [])
                    for chunk in output_array:
                        if isinstance(chunk, dict):
                            chunk_content = chunk.get("content")
                            if isinstance(chunk_content, list):
                                for piece in chunk_content:
                                    if isinstance(piece, dict):
                                        text = piece.get("text", "")
                                        if text:
                                            content_text = text
                                            break
                            elif isinstance(chunk_content, str):
                                content_text = chunk_content
                        if content_text:
                            break
                
                content_text = content_text.strip()
                decision = _parse_decision_from_text(content_text)
                
                # Extract token usage (Responses API uses input_tokens/output_tokens)
                usage = response_body.get("usage", {})
                input_tokens = usage.get("input_tokens", 0) or 0
                output_tokens = usage.get("output_tokens", 0) or 0
                tokens_used = input_tokens + output_tokens if (input_tokens or output_tokens) else None
                
                results_map[idx] = LLMResponse(
                    decision=decision,
                    raw_response=content_text,
                    tokens_used=tokens_used,
                    processing_time=None  # Not available for batch
                )
                
            except Exception as e:
                logger.error(f"Error parsing batch result line: {e}")
                continue
        
        # Convert map to ordered list
        responses = []
        for idx in range(expected_count):
            if idx in results_map:
                responses.append(results_map[idx])
            else:
                logger.warning(f"Missing result for request-{idx}")
                responses.append(LLMResponse(
                    decision=LLMDecision.ERROR,
                    raw_response="",
                    error_message="Result not found in batch output"
                ))
        
        return responses
    
    def _estimate_cost(self, total_tokens: int) -> float:
        """Estimate cost with 50% batch discount."""
        # Use base pricing then apply 50% discount
        if "gpt-4o" in self.model.lower():
            cost_per_1k = 0.0025  # Example: gpt-4o pricing
        elif "gpt-4" in self.model.lower():
            cost_per_1k = 0.03  # Example: gpt-4 pricing
        else:
            cost_per_1k = 0.0003  # Default to gpt-4o-mini pricing
        
        # Apply 50% batch discount
        return (total_tokens / 1000.0) * cost_per_1k * 0.5


class OllamaClient(BaseLLMClient):
    def __init__(self, model: str = "codellama:7b", base_url: Optional[str] = None):
        super().__init__()
        self.model = model
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.api_url = f"{self.base_url}/api/generate"
        logger.info(f"Initialized Ollama client with model: {model} @ {self.base_url}")

    def _enforce_rate_limit(self):
        """Override to disable rate limiting for local Ollama models."""
        pass

    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        start = time.time()
        for attempt in range(self.max_retries):
            try:
                self._enforce_rate_limit()
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                payload = {
                    "model": self.model,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "num_predict": max_tokens,
                    },
                }
                r = requests.post(self.api_url, json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                content = (data.get("response") or "").strip()
                decision = _parse_decision_from_text(content)
                tokens_used = (data.get("prompt_eval_count", 0) or 0) + (data.get("eval_count", 0) or 0)
                return LLMResponse(
                    decision=decision,
                    raw_response=content,
                    processing_time=time.time() - start,
                    tokens_used=tokens_used,
                )
            except Exception as e:
                logger.warning(f"Ollama call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    return LLMResponse(LLMDecision.ERROR, "", processing_time=time.time() - start, error_message=str(e))


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-latest"):
        super().__init__()
        if not ANTHROPIC_AVAILABLE:
            raise ImportError("Anthropic library not installed. Run: pip install anthropic")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY or pass api_key")
        self.model = model
        self.client = Anthropic(api_key=self.api_key)
        logger.info(f"Initialized Anthropic client with model: {model}")

    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        start = time.time()
        for attempt in range(self.max_retries):
            try:
                self._enforce_rate_limit()
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                # Anthropic returns a list of content blocks
                content_parts = msg.content or []
                text = "".join([getattr(part, "text", "") for part in content_parts]).strip()
                decision = _parse_decision_from_text(text)
                usage = getattr(msg, "usage", None)
                total_tokens = None
                if usage and hasattr(usage, "input_tokens") and hasattr(usage, "output_tokens"):
                    total_tokens = int(usage.input_tokens) + int(usage.output_tokens)
                return LLMResponse(
                    decision=decision,
                    raw_response=text,
                    processing_time=time.time() - start,
                    tokens_used=total_tokens,
                )
            except Exception as e:
                logger.warning(f"Anthropic call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    return LLMResponse(LLMDecision.ERROR, "", processing_time=time.time() - start, error_message=str(e))


class GrokClient(BaseLLMClient):
    """Client for xAI Grok models using native xAI SDK.

    Defaults:
      - model: grok-code-fast-1
      - api key env: XAI_API_KEY (fallback: GROK_API_KEY)
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "grok-code-fast-1", base_url: Optional[str] = None):
        super().__init__()
        if not XAI_AVAILABLE:
            raise ImportError("xai_sdk not installed. Run: pip install xai_sdk")
        self.model = model
        self.api_key = api_key or os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY")
        if not self.api_key:
            raise ValueError("Grok API key required. Set XAI_API_KEY or GROK_API_KEY or pass api_key")
        self.client = Client(api_key=self.api_key)
        self.base_url = base_url or os.getenv("GROK_BASE_URL") or os.getenv("XAI_BASE_URL") or "https://api.x.ai"
        logger.info(f"Initialized Grok (xAI) client with model: {model} @ {self.base_url}")

    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        start = time.time()
        for attempt in range(self.max_retries):
            try:
                self._enforce_rate_limit()
                # Use xAI SDK typed message helpers per official docs
                try:
                    from xai_sdk.chat import user as xai_user, system as xai_system
                except Exception as import_err:
                    raise RuntimeError(f"Failed to import xai_sdk.chat helpers: {import_err}")

                # Create chat session and append typed messages
                chat = self.client.chat.create(model=self.model)
                chat.append(xai_system(SYSTEM_PROMPT))
                chat.append(xai_user(prompt))
                
                # Get response
                response = chat.sample()
                content = response.content.strip()
                decision = _parse_decision_from_text(content)
                
                # Note: xAI SDK doesn't provide token usage in the same way
                # We'll estimate based on input/output length
                estimated_tokens = len(prompt.split()) + len(content.split())
                
                return LLMResponse(
                    decision=decision,
                    raw_response=content,
                    processing_time=time.time() - start,
                    tokens_used=estimated_tokens,
                )
            except Exception as e:
                logger.warning(f"Grok call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    return LLMResponse(LLMDecision.ERROR, "", processing_time=time.time() - start, error_message=str(e))


class OpenAICompatibleClient(BaseLLMClient):
    """Generic client for OpenAI-compatible HTTP APIs (e.g., vLLM, OpenRouter, third-party providers).

    Supports custom headers via environment variables for providers like OpenRouter:
      - OPENROUTER_REFERRER → sets HTTP-Referer and Referer headers
      - OPENROUTER_TITLE → sets X-Title header
      - OPENAI_COMPATIBLE_HEADERS → JSON object of extra headers to merge
      - OPENAI_COMPATIBLE_EXTRA_BODY → JSON object merged into request body
    """

    def __init__(self, base_url: str, api_key: Optional[str], model: str, extra_headers: Optional[Dict[str, str]] = None):
        super().__init__()
        if not base_url:
            raise ValueError("base_url is required for OpenAI-compatible client")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_COMPATIBLE_API_KEY")
        self.model = model
        # Prepare optional headers (for OpenRouter and others)
        headers_from_env: Dict[str, str] = {}
        referer = os.getenv("OPENROUTER_REFERRER") or os.getenv("OPENROUTER_REFERER") or os.getenv("OPENROUTER_HTTP_REFERER")
        if referer:
            headers_from_env["HTTP-Referer"] = referer
            headers_from_env["Referer"] = referer  # include both for compatibility
        title = os.getenv("OPENROUTER_TITLE")
        if title:
            headers_from_env["X-Title"] = title
        try:
            extra_json = os.getenv("OPENAI_COMPATIBLE_HEADERS")
            if extra_json:
                headers_from_env.update(json.loads(extra_json))
        except Exception:
            logger.warning("Failed to parse OPENAI_COMPATIBLE_HEADERS; expected JSON object")
        # Allow direct injection via constructor to override env
        self.extra_headers = {**headers_from_env, **(extra_headers or {})}
        # Optional extra body for provider-specific fields
        try:
            extra_body_json = os.getenv("OPENAI_COMPATIBLE_EXTRA_BODY")
            self.extra_body = json.loads(extra_body_json) if extra_body_json else None
        except Exception:
            logger.warning("Failed to parse OPENAI_COMPATIBLE_EXTRA_BODY; expected JSON object")
        logger.info(f"Initialized OpenAI-compatible client with model: {model} @ {self.base_url}")

    def evaluate_detection(self, prompt: str, max_tokens: int = 50) -> LLMResponse:
        start = time.time()
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        # Merge any extra headers (e.g., OpenRouter's Referer/X-Title)
        if self.extra_headers:
            headers.update(self.extra_headers)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        # Merge any provider-specific extra body
        if getattr(self, "extra_body", None):
            try:
                # shallow merge; extra fields can override defaults if needed
                payload.update(self.extra_body)
            except Exception:
                logger.warning("Failed merging OPENAI_COMPATIBLE_EXTRA_BODY into payload")
        for attempt in range(self.max_retries):
            try:
                self._enforce_rate_limit()
                r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=120)
                r.raise_for_status()
                data = r.json()
                content = (data.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
                decision = _parse_decision_from_text(content)
                usage = data.get("usage") or {}
                tokens = (usage.get("total_tokens") or 0)
                return LLMResponse(decision=decision, raw_response=content, processing_time=time.time() - start, tokens_used=tokens)
            except Exception as e:
                logger.warning(f"OpenAI-compatible call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    return LLMResponse(LLMDecision.ERROR, "", processing_time=time.time() - start, error_message=str(e))



def create_llm_client(
    provider: str = Provider.OPENAI.value,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> BaseLLMClient:
    prov = Provider(provider)
    if prov == Provider.OPENAI:
        return OpenAIClient(api_key=api_key, model=model)
    if prov == Provider.OPENAI_BATCH:
        return OpenAIBatchClient(api_key=api_key, model=model)
    if prov == Provider.OLLAMA:
        return OllamaClient(model=model, base_url=base_url)
    if prov == Provider.ANTHROPIC:
        return AnthropicClient(api_key=api_key, model=model)
    if prov == Provider.GROK:
        return GrokClient(api_key=api_key, model=model, base_url=base_url)
    if prov == Provider.OPENAI_COMPATIBLE:
        if not base_url:
            raise ValueError("base_url is required for openai_compatible provider")
        return OpenAICompatibleClient(base_url=base_url, api_key=api_key, model=model)
    raise ValueError(f"Unsupported provider: {provider}")


# Backward-compatibility alias
GPT4OMiniClient = OpenAIClient


def main():
    try:
        client = OpenAIClient()
        test_prompt = (
            "You are an expert in Infrastructure-as-Code security analysis.\n\n"
            "Given this code snippet, is this a hard-coded secret? Answer YES or NO only.\n\n"
            "Code:\napi_key = \"sk-1234567890abcdef\"\n\nAnswer:"
        )
        print("Testing LLM client with simple prompt...")
        response = client.evaluate_detection(test_prompt)
        print(f"Decision: {response.decision}")
        print(f"Raw response: {response.raw_response}")
        print(f"Processing time: {response.processing_time:.2f}s")
    except Exception as e:
        print(f"Test failed (likely missing API key): {e}")


if __name__ == "__main__":
    main()