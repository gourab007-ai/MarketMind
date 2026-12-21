"""
MarketMind Financial Metric Extraction Module

Extracts key financial metrics (revenue, gross margin, EPS, guidance outlook)
from parsed transcript segments with source quotes, currency/unit metadata,
and confidence scoring. Persists records into the extracted_metrics table.
"""

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger
from sqlalchemy.orm import Session

from src.db.connection import get_session
from src.db.models import (
    EarningsCall,
    ExtractedMetric,
    SegmentType,
    SpeakerRole,
    TranscriptSegment,
)

# Sentences expressing forward guidance (distinct from "above/below our prior outlook/guidance")
FORWARD_GUIDANCE_RE = re.compile(
    r"\b(?:"
    r"we\s+expect|we\s+now\s+expect|expecting|is\s+expected\s+to|are\s+expected\s+to|"
    r"we\s+forecast|we'?re\s+forecasting|forecasting|forecast\s+(?:at|a|of)|"
    r"we\s+guide|we\s+are\s+guiding|we'?re\s+guiding|have\s+just\s+guided|"
    r"guide\s+a\s+net\s+sales|guiding\s+(?:our\s+)?(?:q[1-4]|first|second|third|fourth|revenue|gross)|"
    r"guidance\s+(?:for|is)\b|outlook\s+(?:for|is)\b|projected\s+to|we\s+project|we\s+anticipate|"
    r"run\s+rate|long[- ]term\s+(?:gross\s+margin\s+)?target|target\s+model|"
    r"opportunity\s+for\s+20\d\d|for\s+the\s+next\s+quarter|next[- ]quarter\s+(?:outlook|guidance)"
    r")\b",
    re.I,
)

# Full-year / annual totals that should not be confused with quarterly actuals
ANNUAL_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"full[- ]year|fiscal\s+year\s+(?:revenue|net\s+sales|gross\s+margin|20\d\d)|"
    r"annual\s+(?:revenue|net\s+sales|gross\s+margin)|for\s+the\s+(?:full\s+)?year|"
    r"in\s+fiscal\s+20\d\d|for\s+fiscal\s+20\d\d|for\s+20\d\d|by\s+20\d\d|"
    r"bandwidth\s+between"
    r")\b",
    re.I,
)

# Sub-segment qualifiers that disqualify a mention from being consolidated company revenue
SUBSEGMENT_PREFIX_RE = re.compile(
    r"\b(?:"
    r"gaming|automotive|pro(?:fessional)?\s+visualization|data\s*center|hyperscale|"
    r"acie|ccg|ccpg|dcai|nex|ifs|foundry|mobileye|altera|client|embedded|segment|"
    r"chipset|licensing|qct|qtl|handset|iot|installed\s+base|oem|networking|"
    r"compute|non-handset|system\s+sales|intel\s+products|ai|gpu|cpu|custom|"
    r"other|switch\s+market|celestial|smartphone|infrastructure|graphics|wafer|"
    r"memory|logic|euv|duv|excluding|external|accelerated|deferred|defer"
    r")\b",
    re.I,
)


class FinancialMetricExtractor:
    """Extracts reported financial metrics and guidance from earnings call segments."""

    def __init__(self):
        self.dollar_num_re = r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*(billion|million|trillion|B|M|T)?"
        self.money_re = (
            r"(?:(US\$|USD|NT\$|TWD|EUR|€|\$)\s*)?"
            r"([0-9]+(?:\.[0-9]+)?)\s*(billion|million|trillion|B|M|T)\b"
        )
        self.pct_re = r"([0-9]+(?:\.[0-9]+)?)\s*(?:%|percent)"

    def _parse_dollar_value(self, num_str: str, magnitude: Optional[str]) -> Tuple[float, str]:
        """Convert USD number + magnitude into standard numeric value and unit."""
        val = float(num_str)
        mag = (magnitude or "").lower()
        if mag in ("billion", "b"):
            return round(val, 4), "USD_B"
        if mag in ("million", "m"):
            return round(val / 1000.0, 4), "USD_B"
        if mag in ("trillion", "t"):
            return round(val * 1000.0, 4), "USD_B"
        return round(val, 4), "USD"

    def _parse_money_value(
        self, currency_sym: Optional[str], num_str: str, magnitude: Optional[str]
    ) -> Tuple[float, str, str]:
        """Convert currency symbol + number + magnitude into (billions_val, unit, currency)."""
        val = float(num_str)
        mag = (magnitude or "").lower()
        if mag in ("billion", "b"):
            scaled = val
        elif mag in ("million", "m"):
            scaled = val / 1000.0
        elif mag in ("trillion", "t"):
            scaled = val * 1000.0
        else:
            scaled = val

        sym = (currency_sym or "$").upper()
        if sym in ("€", "EUR"):
            return round(scaled, 4), "EUR_B", "EUR"
        if sym in ("NT$", "TWD"):
            return round(scaled, 4), "TWD_B", "TWD"
        return round(scaled, 4), "USD_B", "USD"

    def _is_forward_guidance_sentence(self, sentence: str, is_outlook_context: bool) -> bool:
        """Determine whether a sentence reports forward guidance rather than actual results."""
        if FORWARD_GUIDANCE_RE.search(sentence):
            return True
        if is_outlook_context and not re.search(
            r"\b(?:above|below|ahead\s+of|exceeded|better\s+than|beat|in\s+line\s+with)\s+(?:our\s+)?(?:prior\s+)?(?:outlook|guidance)\b",
            sentence,
            re.I,
        ):
            return True
        return False

    def _is_annual_sentence(self, sentence: str) -> bool:
        """Return True if the sentence describes full-year/annual figures rather than quarterly."""
        if ANNUAL_CONTEXT_RE.search(sentence):
            return True
        # TSMC annual calls pair USD ~90-122B with TWD trillions in the same sentence
        if re.search(r"(?:TWD|NT\$)\s*[0-9]+(?:\.[0-9]+)?\s*trillion", sentence, re.I):
            return True
        # QCOM full-year summary sentences pair annual revenue with annual EPS > $5
        if "eps" in sentence.lower() and re.search(
            r"eps\s+(?:of|was)\s+\$(?:[5-9]|[1-9]\d)(?:\.[0-9]+)?", sentence, re.I
        ):
            return True
        return False

    def extract_from_sentence(
        self,
        sentence: str,
        speaker_role: SpeakerRole,
        is_outlook_context: bool,
        call_period: str,
    ) -> List[Dict[str, Any]]:
        """Extract financial metrics from a single sentence."""
        metrics: List[Dict[str, Any]] = []
        s_clean = re.sub(r"\s+", " ", sentence).strip()
        if not s_clean:
            return metrics
        s_lower = s_clean.lower()

        is_guidance_sent = self._is_forward_guidance_sentence(s_clean, is_outlook_context)
        is_annual_sent = self._is_annual_sentence(s_clean)

        # 1. Consolidated Quarterly Revenue (Reported Actual)
        if ("revenue" in s_lower or "net sales" in s_lower) and not is_guidance_sent and not is_annual_sent:
            rev_patterns = [
                (
                    0.96,
                    r"(?:total|consolidated|quarterly|first[- ]quarter|second[- ]quarter|"
                    r"third[- ]quarter|fourth[- ]quarter|q[1-4]|fiscal\s+q[1-4]|record\s+q[1-4]|total\s+net)\s+"
                    r"(?:revenues?|net\s+sales)(?:\s+for\s+the\s+[^,.]{0,30})?\s+"
                    r"(?:of|was|were|reached|totaled|came\s+in\s+at)\s+"
                    r"(?:approximately\s+|about\s+|a\s+record\s+)?" + self.money_re,
                ),
                (
                    0.95,
                    r"(?:total|first[- ]quarter|second[- ]quarter|third[- ]quarter|fourth[- ]quarter|"
                    r"q[1-4]|fiscal\s+q[1-4]|in\s+us\s+dollar\s+terms?,)\s*"
                    r"(?:revenues?|net\s+sales)\s+"
                    r"(?:increased|grew|rose|declined|decreased|fell|was\s+up|was\s+down)"
                    r"[^.]{0,55}?\bto\s+(?:a\s+record\s+|approximately\s+)?" + self.money_re,
                ),
                (
                    0.92,
                    r"(?:net\s+sales\s+for\s+the\s+quarter|net\s+sales)\s+"
                    r"(?:of|was|were|reached|totaled|came\s+in\s+at)\s+"
                    r"(?:approximately\s+|about\s+)?" + self.money_re,
                ),
                (
                    0.90,
                    r"(?:non-gaap\s+|gaap\s+|record\s+)?revenues?\s+"
                    r"(?:of|was|were|reached|totaled|came\s+in\s+at)\s+"
                    r"(?:approximately\s+|about\s+|a\s+record\s+)?" + self.money_re,
                ),
                (
                    0.88,
                    r"(?:revenues?|net\s+sales)\s+"
                    r"(?:increased|grew|rose|declined|decreased|fell)"
                    r"[^.]{0,55}?\bto\s+(?:a\s+record\s+|approximately\s+)?" + self.money_re,
                ),
            ]
            for conf, pat in rev_patterns:
                m = re.search(pat, s_clean, re.I)
                if not m:
                    continue
                # Inspect only the text leading into the matched revenue phrase for sub-segment qualifiers
                prefix_window = s_clean[max(0, m.start() - 50) : m.start() + 25]
                if SUBSEGMENT_PREFIX_RE.search(prefix_window):
                    continue
                val, unit, curr = self._parse_money_value(m.group(1), m.group(2), m.group(3))
                if 0.5 <= val <= 200.0:
                    metrics.append({
                        "metric_name": "revenue",
                        "value": val,
                        "unit": unit,
                        "currency": curr,
                        "period": call_period,
                        "is_guidance": False,
                        "speaker_role": speaker_role,
                        "quote": s_clean,
                        "confidence": conf,
                    })
                    break

        # 2. Data Center Revenue (Sub-segment tracked separately)
        if (
            "data center" in s_lower
            and not is_guidance_sent
            and not is_annual_sent
            and ("revenue of $" in s_lower or "revenue was $" in s_lower or "record $" in s_lower)
        ):
            m = re.search(
                r"data\s+center(?:\s+revenue)?\s+(?:of|was|reached|record)\s+" + self.dollar_num_re,
                s_clean,
                re.I,
            )
            if m:
                val, unit = self._parse_dollar_value(m.group(1), m.group(2))
                metrics.append({
                    "metric_name": "datacenter_revenue",
                    "value": val,
                    "unit": unit,
                    "currency": "USD",
                    "period": call_period,
                    "is_guidance": False,
                    "speaker_role": speaker_role,
                    "quote": s_clean,
                    "confidence": 0.95,
                })

        # 3. Revenue Growth YoY %
        if (
            ("revenue" in s_lower or "up" in s_lower or "grew" in s_lower)
            and ("year-over-year" in s_lower or "year-on-year" in s_lower or "yoy" in s_lower)
            and not is_guidance_sent
        ):
            m = re.search(
                r"(?:up|grew|growth\s+of)\s+" + self.pct_re + r"\s*(?:year-over-year|year-on-year|yoy)",
                s_clean,
                re.I,
            )
            if m:
                metrics.append({
                    "metric_name": "revenue_growth_yoy",
                    "value": float(m.group(1)),
                    "unit": "percent",
                    "currency": None,
                    "period": call_period,
                    "is_guidance": False,
                    "speaker_role": speaker_role,
                    "quote": s_clean,
                    "confidence": 0.90,
                })

        # 4. Consolidated Quarterly Gross Margin % (clause-level GAAP vs Non-GAAP disambiguation)
        if "gross margin" in s_lower and not is_guidance_sent and not is_annual_sent:
            gm_subseg_re = re.compile(r"\b(?:products|segment|excluding)\b", re.I)
            found_specific = False

            m_ng = re.search(
                r"non-gaap\s+gross\s+margins?(?:\s+for\s+the\s+[^,]{0,25})?\s+"
                r"(?:was|were|of|reached|came\s+in\s+at|at)\s+(?:approximately\s+)?" + self.pct_re,
                s_clean,
                re.I,
            )
            if m_ng and not gm_subseg_re.search(s_clean[max(0, m_ng.start() - 40) : m_ng.start()]):
                val = float(m_ng.group(1))
                if 10.0 <= val <= 95.0:
                    metrics.append({
                        "metric_name": "non_gaap_gross_margin",
                        "value": val,
                        "unit": "percent",
                        "currency": None,
                        "period": call_period,
                        "is_guidance": False,
                        "speaker_role": speaker_role,
                        "quote": s_clean,
                        "confidence": 0.96,
                    })
                    found_specific = True

            m_g = re.search(
                r"(?<!non-)gaap\s+gross\s+margins?(?:\s+for\s+the\s+[^,]{0,25})?\s+"
                r"(?:was|were|of|reached|came\s+in\s+at|at)\s+(?:approximately\s+)?" + self.pct_re,
                s_clean,
                re.I,
            )
            if m_g and not gm_subseg_re.search(s_clean[max(0, m_g.start() - 40) : m_g.start()]):
                val = float(m_g.group(1))
                if 10.0 <= val <= 95.0:
                    metrics.append({
                        "metric_name": "gaap_gross_margin",
                        "value": val,
                        "unit": "percent",
                        "currency": None,
                        "period": call_period,
                        "is_guidance": False,
                        "speaker_role": speaker_role,
                        "quote": s_clean,
                        "confidence": 0.96,
                    })
                    found_specific = True

            if not found_specific:
                m_gen = re.search(
                    r"gross\s+margins?(?:\s+for\s+the\s+[^,]{0,25})?\s+"
                    r"(?:was|were|of|reached|came\s+in\s+at|"
                    r"(?:increased|decreased|grew|rose|declined|fell|expanded|contracted)[^.]{0,55}?\bto)\s+"
                    r"(?:approximately\s+)?" + self.pct_re,
                    s_clean,
                    re.I,
                )
                if m_gen and not gm_subseg_re.search(s_clean[max(0, m_gen.start() - 40) : m_gen.start()]):
                    val = float(m_gen.group(1))
                    if 10.0 <= val <= 95.0:
                        metric_name = (
                            "non_gaap_gross_margin" if "non-gaap" in s_lower else "gaap_gross_margin"
                        )
                        metrics.append({
                            "metric_name": metric_name,
                            "value": val,
                            "unit": "percent",
                            "currency": None,
                            "period": call_period,
                            "is_guidance": False,
                            "speaker_role": speaker_role,
                            "quote": s_clean,
                            "confidence": 0.92,
                        })

        # 5. Diluted EPS (Reported)
        if (
            ("diluted earnings per share" in s_lower or "diluted eps" in s_lower or "eps was $" in s_lower)
            and not is_guidance_sent
        ):
            is_non_gaap = "non-gaap" in s_lower
            m = re.search(
                r"(?:eps|earnings\s+per\s+share)\s+(?:was|of)\s+\$([0-9]+(?:\.[0-9]+)?)",
                s_clean,
                re.I,
            )
            if m:
                val = float(m.group(1))
                metric_name = "non_gaap_eps" if is_non_gaap else "gaap_eps"
                metrics.append({
                    "metric_name": metric_name,
                    "value": val,
                    "unit": "USD",
                    "currency": "USD",
                    "period": call_period,
                    "is_guidance": False,
                    "speaker_role": speaker_role,
                    "quote": s_clean,
                    "confidence": 0.95,
                })

        # 6. Forward Guidance — Revenue & Gross Margin
        if is_guidance_sent:
            m = re.search(
                r"(?:total\s+)?revenue\s+is\s+expected\s+to\s+be\s+" + self.dollar_num_re,
                s_clean,
                re.I,
            ) or re.search(
                r"(?:expect|forecast)\s+(?:(?:first|second|third|fourth)[- ]quarter\s+|q[1-4]\s+)?(?:total\s+)?revenue\s+(?:of|to\s+be)\s+"
                + self.dollar_num_re,
                s_clean,
                re.I,
            )
            if m:
                val, unit = self._parse_dollar_value(m.group(1), m.group(2))
                metrics.append({
                    "metric_name": "guidance_revenue",
                    "value": val,
                    "unit": unit,
                    "currency": "USD",
                    "period": "Next Quarter Outlook",
                    "is_guidance": True,
                    "speaker_role": speaker_role,
                    "quote": s_clean,
                    "confidence": 0.95,
                })

            m_gm = re.search(
                r"gross\s+margins?\s+(?:are|is)?\s*expected\s+to\s+be\s+" + self.pct_re,
                s_clean,
                re.I,
            ) or re.search(
                r"gross\s+margins?\s+outlook\s+is\s+" + self.pct_re,
                s_clean,
                re.I,
            )
            if m_gm:
                val = float(m_gm.group(1))
                is_non_gaap = "non-gaap" in s_lower
                metric_name = (
                    "guidance_non_gaap_gross_margin" if is_non_gaap else "guidance_gaap_gross_margin"
                )
                metrics.append({
                    "metric_name": metric_name,
                    "value": val,
                    "unit": "percent",
                    "currency": None,
                    "period": "Next Quarter Outlook",
                    "is_guidance": True,
                    "speaker_role": speaker_role,
                    "quote": s_clean,
                    "confidence": 0.95,
                })

        return metrics

    def extract_from_segment(self, segment: TranscriptSegment, call_period: str) -> List[Dict[str, Any]]:
        """Split segment into sentences and extract financial metrics."""
        text = segment.text
        sentences = re.split(r"(?<=[.!?])\s+", text)
        outlook_countdown = 0

        extracted = []
        for s in sentences:
            s_low = s.lower()
            if any(k in s_low for k in ("turn to the outlook", "turning to our outlook", "guidance for the next", "outlook for the next")):
                outlook_countdown = 6
            if any(k in s_low for k in ("question-and-answer", "first question", "operator:")):
                outlook_countdown = 0

            results = self.extract_from_sentence(
                sentence=s,
                speaker_role=segment.speaker_role,
                is_outlook_context=(outlook_countdown > 0),
                call_period=call_period,
            )
            if outlook_countdown > 0:
                outlook_countdown -= 1
            for item in results:
                item["call_id"] = segment.call_id
                extracted.append(item)

        return extracted

    def extract_for_call(self, call_id: int, session: Optional[Session] = None) -> List[ExtractedMetric]:
        """Extract and persist all metrics for a given call ID."""
        close_session = False
        if session is None:
            session = get_session()
            close_session = True

        try:
            call = session.query(EarningsCall).filter_by(call_id=call_id).first()
            if not call:
                raise ValueError(f"EarningsCall ID {call_id} not found.")

            call_period = f"{call.quarter} FY{call.fiscal_year}"

            segments = (
                session.query(TranscriptSegment)
                .filter_by(call_id=call_id)
                .order_by(TranscriptSegment.segment_order)
                .all()
            )

            session.query(ExtractedMetric).filter_by(call_id=call_id).delete()
            session.flush()

            saved_metrics = []
            seen_signatures = set()

            for seg in segments:
                if seg.segment_type in (SegmentType.PREPARED_REMARKS, SegmentType.QA_ANSWER, SegmentType.OTHER):
                    items = self.extract_from_segment(seg, call_period)
                    for item in items:
                        sig = (item["metric_name"], item["value"], item["unit"], item["is_guidance"])
                        if sig in seen_signatures:
                            continue
                        seen_signatures.add(sig)

                        metric_obj = ExtractedMetric(
                            call_id=call_id,
                            metric_name=item["metric_name"],
                            value=item["value"],
                            unit=item["unit"],
                            currency=item["currency"],
                            period=item["period"],
                            is_guidance=item["is_guidance"],
                            speaker_role=item["speaker_role"],
                            quote=item["quote"],
                            confidence=item["confidence"],
                        )
                        session.add(metric_obj)
                        saved_metrics.append(metric_obj)

            session.commit()
            logger.info(f"Extracted {len(saved_metrics)} metrics for call_id={call_id} ({call_period}).")
            return saved_metrics

        except Exception as e:
            session.rollback()
            logger.error(f"Failed metric extraction for call_id={call_id}: {e}")
            raise
        finally:
            if close_session:
                session.close()


def extract_all_calls():
    """Run financial metric extraction across all ingested calls in the database."""
    session = get_session()
    extractor = FinancialMetricExtractor()
    try:
        calls = session.query(EarningsCall).order_by(EarningsCall.call_id).all()
        logger.info(f"Running financial metric extraction on {len(calls)} calls...")
        total_extracted = 0
        for c in calls:
            metrics = extractor.extract_for_call(c.call_id, session=session)
            total_extracted += len(metrics)
        logger.info(f"Extracted {total_extracted} total metrics.")
    finally:
        session.close()


if __name__ == "__main__":
    extract_all_calls()
