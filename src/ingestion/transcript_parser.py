"""
MarketMind Transcript Parser & Ingestion Module

Ingests PDF earnings call transcripts, links local MP3 audio files when present,
splits Prepared Remarks vs. Q&A, labels speakers, estimates segment timestamps,
and persists records to SQLite / PostgreSQL.
"""

import csv
import os
import sys
import re
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf
from loguru import logger
from sqlalchemy.orm import Session

from src.config import DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.db.connection import get_session, init_database
from src.db.models import (
    Company, EarningsCall, TranscriptSegment,
    SpeakerRole, SegmentType, CallStatus
)

VERIFIED_DATES_PATH = DATA_DIR / "metadata" / "verified_call_dates.csv"
VALID_DATE_SOURCES = {"pdf_header", "sec_filing", "investor_relations", "manual_verified", "unresolved"}


def load_verified_call_dates(csv_path: Path = VERIFIED_DATES_PATH) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Load externally verified earnings-call date metadata keyed by (ticker, quarter, fiscal_year)."""
    lookup: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if not csv_path.exists():
        return lookup
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tkr = (row.get("ticker") or "").strip().upper()
                qtr = (row.get("quarter") or "").strip().upper()
                fy_raw = (row.get("fiscal_year") or "").strip()
                if not (tkr and qtr and fy_raw.isdigit()):
                    continue
                lookup[(tkr, qtr, int(fy_raw))] = row
    except Exception as e:
        logger.warning(f"Failed loading verified call dates from {csv_path}: {e}")
    return lookup

COMPANY_PROFILES = {
    "NVDA": {
        "name": "NVIDIA Corporation",
        "sector": "Semiconductors",
        "exchange": "NASDAQ",
        "ceos": ["Jensen Huang", "Jen Hsun Huang"],
        "cfos": ["Colette M. Kress", "Colette Kress"],
    },
    "AMD": {
        "name": "Advanced Micro Devices, Inc.",
        "sector": "Semiconductors",
        "exchange": "NASDAQ",
        "ceos": ["Lisa Su", "Lisa T. Su"],
        "cfos": ["Devinder Kumar", "Jean Hu"],
    },
    "INTC": {
        "name": "Intel Corporation",
        "sector": "Semiconductors",
        "exchange": "NASDAQ",
        "ceos": ["Patrick Gelsinger", "Pat Gelsinger"],
        "cfos": ["David Zinsner", "Dave Zinsner"],
    },
    "QCOM": {
        "name": "Qualcomm Incorporated",
        "sector": "Semiconductors",
        "exchange": "NASDAQ",
        "ceos": ["Cristiano Amon", "Cristiano R. Amon"],
        "cfos": ["Akash Palkhiwala"],
    },
    "TSM": {
        "name": "Taiwan Semiconductor Manufacturing Company Limited",
        "sector": "Semiconductors",
        "exchange": "NYSE",
        "ceos": ["C.C. Wei", "Che-Chia Wei", "Mark Liu"],
        "cfos": ["Wendell Huang"],
    },
    "TSMC": {
        "name": "Taiwan Semiconductor Manufacturing Company Limited",
        "sector": "Semiconductors",
        "exchange": "NYSE",
        "ceos": ["C.C. Wei", "Che-Chia Wei", "Mark Liu"],
        "cfos": ["Wendell Huang"],
    },
    "ASML": {
        "name": "ASML Holding N.V.",
        "sector": "Semiconductor Equipment",
        "exchange": "NASDAQ",
        "ceos": ["Peter Wennink", "Christophe Fouquet"],
        "cfos": ["Roger Dassen"],
    },
    "MRVL": {
        "name": "Marvell Technology, Inc.",
        "sector": "Semiconductors",
        "exchange": "NASDAQ",
        "ceos": ["Matthew J. Murphy", "Matt Murphy"],
        "cfos": ["Willem Meintjes"],
    },
}


def find_audio_for_call(ticker: str, quarter: str, fiscal_year: int) -> Optional[str]:
    """Find matching raw audio MP3 file for a given call."""
    raw_audio = RAW_DATA_DIR / "MP3 RECORDINGS"
    if not raw_audio.exists():
        return None

    # Try pattern like NVDA-Q1-2024.mp3 or Q1-2024.mp3
    candidates = [
        f"{ticker}-{quarter}-{fiscal_year}.mp3",
        f"{ticker}_{quarter}_{fiscal_year}.mp3",
        f"{quarter}-{fiscal_year}.mp3",
    ]
    for pattern in candidates:
        matches = list(raw_audio.rglob(pattern))
        if matches:
            return str(matches[0])

    # Fallback search by quarter and year
    for f in raw_audio.rglob("*.mp3"):
        fname = f.name.upper()
        if quarter.upper() in fname and str(fiscal_year) in fname:
            return str(f)

    return None


def get_mp3_duration_seconds(file_path: Optional[str]) -> float:
    """Calculate audio recording duration in seconds from MP3 headers/size."""
    if not file_path or not Path(file_path).exists():
        return 3600.0  # default 60 minutes

    try:
        size_bytes = os.path.getsize(file_path)
        with open(file_path, "rb") as f:
            data = f.read(4096)
            offset = 0
            if data[:3] == b"ID3":
                tag_size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
                offset = 10 + tag_size
            audio_bytes = max(0, size_bytes - offset)
            # Webcast audio is standard 128 kbps (16,000 bytes/sec)
            duration = audio_bytes / 16000.0
            return max(600.0, min(7200.0, duration))
    except Exception:
        return 3600.0


class TranscriptParser:
    """Parses earnings call transcript PDFs into structured metadata, speaker turns, and audio timestamps."""

    def __init__(self, use_verified_metadata: bool = True, verified_dates_path: Path = VERIFIED_DATES_PATH):
        self.use_verified_metadata = use_verified_metadata
        self.verified_dates = load_verified_call_dates(verified_dates_path) if use_verified_metadata else {}

    def extract_raw_text(self, pdf_path: Path | str) -> str:
        """Extract text from PDF pages, filtering footers, running headers, and special artifacts."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Transcript PDF not found: {pdf_path}")

        doc = pymupdf.open(str(pdf_path))
        cleaned_pages = []

        for page in doc:
            lines = page.get_text().split("\n")
            filtered_lines = []
            for line in lines:
                s = line.strip()
                # Skip header/footer artifacts
                if re.match(
                    r"^(?:1-877-FACTSET|Total Pages:|Copyright ©|Page \d+ of \d+|\d+$|Corrected Transcript|ORIGINAL TRANSCRIPT|TRANSCRIPT FACTSET)",
                    s,
                    re.I,
                ):
                    continue
                # Skip dotted line dividers
                if re.match(r"^\.{5,}$", s):
                    continue
                # Skip special unicode artifacts (e.g. \ueddb)
                if s == "\ueddb" or s == "":
                    continue
                # Skip common running headers (e.g., "NVIDIA Corp. (NVDA) — Q1 2023 ...", "AMD — Q1 2024 ...")
                if re.match(r"^(?:NVIDIA|AMD|INTEL|QUALCOMM|ASML|MARVELL|TSMC)\s+Corp(?:oration)?\s*[-—–]?\s*(?:\([A-Z]+\))?.*?Earnings.*?Transcript", s, re.I):
                    continue
                filtered_lines.append(s)
            cleaned_pages.append("\n".join(filtered_lines))

        return "\n".join(cleaned_pages)

    def extract_metadata(self, pdf_path: Path | str, text: str) -> Dict[str, Any]:
        """Extract Ticker, Company Name, Quarter, Fiscal Year, and Call Date."""
        path_str = str(pdf_path).replace("\\", "/")
        path_upper = path_str.upper()
        header_text = text[:4000]

        # 1. Ticker resolution: Priority to parent/grandparent folder
        ticker = None
        for cand_dir in ["NVDA", "AMD", "INTC", "QCOM", "TSMC", "TSM", "ASML", "MRVL"]:
            if f"/{cand_dir}/" in path_upper or f"\\{cand_dir}\\" in path_upper:
                ticker = "TSM" if cand_dir == "TSMC" else cand_dir
                break

        # 2. Filename or header pattern fallback
        if not ticker:
            ticker_match = (
                re.search(r"([A-Z]{2,5})[-_ ]Q[1-4]", path_str, re.I)
                or re.search(r"\b(NVDA|AMD|INTC|QCOM|TSMC|TSM|ASML|MRVL)\b", path_str, re.I)
                or re.search(r"\(([A-Z]{1,5})\)", header_text)
            )
            if ticker_match:
                cand = ticker_match.group(1).upper()
                if cand not in ["CFO", "CEO", "COO", "CTO", "GAAP", "EPS", "SEC", "NYSE", "LLC", "INC", "CORP", "USA", "USD", "PDF", "US"]:
                    ticker = "TSM" if cand == "TSMC" else cand

        if not ticker:
            ticker = "NVDA"

        # 3. Lookup Company Profile
        profile = COMPANY_PROFILES.get(ticker, {
            "name": f"{ticker} Corporation",
            "sector": "Semiconductors",
            "exchange": "NASDAQ",
            "ceos": [],
            "cfos": [],
        })
        company_name = profile["name"]
        sector = profile.get("sector", "Semiconductors")
        exchange = profile.get("exchange", "NASDAQ")

        # Quarter (priority to path naming if structured like NVDA_Q4_2024 or AMD Q1 2025, else header text)
        quarter = "Q1"
        q_path_match = re.search(r"Q([1-4])", path_str, re.I)
        q_text_match = (
            re.search(r"\b(Q[1-4])\b", header_text, re.I)
            or re.search(r"(first|second|third|fourth)\s+quarter", header_text, re.I)
        )

        if q_path_match:
            quarter = f"Q{q_path_match.group(1)}"
        elif q_text_match:
            q_val = q_text_match.group(1).upper()
            if "FIRST" in q_val:
                quarter = "Q1"
            elif "SECOND" in q_val:
                quarter = "Q2"
            elif "THIRD" in q_val:
                quarter = "Q3"
            elif "FOURTH" in q_val:
                quarter = "Q4"
            else:
                quarter = q_val

        # Fiscal Year (extract year from folder or filename or text)
        fiscal_year = 2026
        fy_path_match = re.search(r"/(202[0-9])/", path_str) or re.search(r"202[0-9]", path_str)
        if fy_path_match:
            fiscal_year = int(fy_path_match.group(0).replace("/", ""))
        else:
            fy_text_match = (
                re.search(r"(?:FY|Fiscal\s*Year\s*|Q[1-4]\s*)(202[0-9])", header_text)
                or re.search(r"\b(202[0-9])\b", header_text)
            )
            if fy_text_match:
                fiscal_year = int(fy_text_match.group(1))

        # Call Date (strict extraction: never fabricate a fallback calendar date)
        call_date: Optional[date] = None
        date_source = "unresolved"
        verification_status = "unresolved"
        verified_call_id: Optional[int] = None

        date_patterns = [
            r"(\d{1,2}-[A-Za-z]{3,9}-\d{4})",
            r"([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})",
            r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
            r"Date:\s*([A-Za-z]+\s+\d{1,2},\s*\d{4})",
        ]
        for p in date_patterns:
            m = re.search(p, header_text, re.I) or re.search(p, path_str, re.I)
            if m:
                d_str = m.group(1).strip()
                for fmt in ["%d-%b-%Y", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d-%B-%Y"]:
                    try:
                        call_date = datetime.strptime(d_str, fmt).date()
                        date_source = "pdf_header"
                        verification_status = "verified"
                        break
                    except ValueError:
                        pass
                if call_date:
                    break

        # If not present in the PDF header/filename, consult verified metadata CSV
        if not call_date and self.use_verified_metadata:
            vrow = self.verified_dates.get((ticker, quarter, fiscal_year))
            if vrow:
                vdate_str = (vrow.get("verified_call_date") or "").strip()
                vsrc = (vrow.get("date_source") or "unresolved").strip()
                vstat = (vrow.get("verification_status") or "unresolved").strip()
                cid_raw = (vrow.get("call_id") or "").strip()
                if cid_raw.isdigit():
                    verified_call_id = int(cid_raw)
                if vdate_str:
                    try:
                        call_date = datetime.strptime(vdate_str, "%Y-%m-%d").date()
                        date_source = vsrc if vsrc in VALID_DATE_SOURCES else "manual_verified"
                        verification_status = vstat or "verified"
                    except ValueError:
                        call_date = None
                        date_source = "unresolved"
                        verification_status = "unresolved"

        if not call_date:
            logger.warning(
                f"Unresolved call_date for {ticker} {quarter} FY{fiscal_year} ({Path(pdf_path).name}); "
                "leaving call_date=None instead of fabricating a fallback date."
            )

        audio_file = find_audio_for_call(ticker, quarter, fiscal_year)

        return {
            "call_id": verified_call_id,
            "pdf_filename": Path(pdf_path).name,
            "ticker": ticker,
            "company_name": company_name,
            "quarter": quarter,
            "fiscal_year": fiscal_year,
            "call_date": call_date,
            "date_source": date_source,
            "verification_status": verification_status,
            "sector": sector,
            "exchange": exchange,
            "audio_path": audio_file,
            "audio_uri": audio_file,
        }

    def _determine_role(self, title_or_desc: str, name: str) -> SpeakerRole:
        """Map title or name to SpeakerRole enum."""
        t = (title_or_desc or "").lower()
        n = name.lower()

        if "chief executive officer" in t or "ceo" in t or "jensen" in n or "jen hsun" in n:
            return SpeakerRole.CEO
        elif "chief financial officer" in t or "cfo" in t or "colette" in n:
            return SpeakerRole.CFO
        elif "chief operating officer" in t or "coo" in t:
            return SpeakerRole.COO
        elif "chief technology officer" in t or "cto" in t:
            return SpeakerRole.CTO
        elif "operator" in t or "operator" in n:
            return SpeakerRole.OPERATOR
        elif "analyst" in t or "securities" in t or "research" in t or "capital" in t or "stanley" in t or "evercore" in t or "jpmorgan" in t:
            return SpeakerRole.ANALYST
        elif "investor relations" in t or "vp" in t or "vice president" in t:
            return SpeakerRole.OTHER
        return SpeakerRole.UNKNOWN

    def extract_participants(self, text: str, mgmt_idx: int) -> Dict[str, Dict[str, Any]]:
        """Parse corporate and analyst participants from the document header."""
        participants: Dict[str, Dict[str, Any]] = {
            "Operator": {"role": SpeakerRole.OPERATOR, "title": "Conference Operator"}
        }

        header = text[:mgmt_idx] if mgmt_idx > 0 else text[:4000]

        # Extract Corporate Participants
        corp_match = re.search(
            r"CORPORATE PARTICIPANTS\s*(.*?)(?:OTHER PARTICIPANTS|CONFERENCE CALL PARTICIPANTS|MANAGEMENT DISCUSSION|A\.\s*Presentation|Presentation|$)",
            header,
            re.S | re.I,
        )
        if corp_match:
            corp_lines = [l.strip() for l in corp_match.group(1).split("\n") if l.strip()]
            i = 0
            while i < len(corp_lines):
                line = corp_lines[i]
                if line.startswith("...") or "Participant" in line or "Title" in line or "Affiliation" in line:
                    i += 1
                    continue
                name = line
                title = corp_lines[i + 1] if i + 1 < len(corp_lines) else ""
                role = self._determine_role(title, name)
                participants[name] = {"role": role, "title": title}
                i += 2

        # Extract Other / Analyst Participants
        other_match = re.search(
            r"(?:OTHER PARTICIPANTS|CONFERENCE CALL PARTICIPANTS.*?)\s*(.*?)(?:MANAGEMENT DISCUSSION|A\.\s*Presentation|Presentation|$)",
            header,
            re.S | re.I,
        )
        if other_match:
            other_lines = [l.strip() for l in other_match.group(1).split("\n") if l.strip()]
            i = 0
            while i < len(other_lines):
                line = other_lines[i]
                if line.startswith("...") or ("Analyst" in line and len(line) < 10) or "Affiliation" in line:
                    i += 1
                    continue
                name = line
                title = other_lines[i + 1] if i + 1 < len(other_lines) else "Analyst"
                role = self._determine_role(title, name)
                if role == SpeakerRole.UNKNOWN:
                    role = SpeakerRole.ANALYST
                participants[name] = {"role": role, "title": title}
                i += 2

        # Fallback names for known executive speakers across all peer companies
        for t_info in COMPANY_PROFILES.values():
            for ceo_name in t_info.get("ceos", []):
                if ceo_name not in participants:
                    participants[ceo_name] = {"role": SpeakerRole.CEO, "title": "CEO"}
            for cfo_name in t_info.get("cfos", []):
                if cfo_name not in participants:
                    participants[cfo_name] = {"role": SpeakerRole.CFO, "title": "CFO"}

        return participants

    def split_sections(self, text: str) -> Tuple[str, str, int, int]:
        """Split text into Management Discussion (Prepared Remarks) and Q&A."""
        mgmt_markers = [
            "MANAGEMENT DISCUSSION SECTION",
            "MANAGEMENT DISCUSSION",
            "Management Discussion Section",
            "Management Discussion",
            "A. Presentation / Management Discussion",
            "Presentation / Management Discussion",
            "Presentation",
            "Executive Remarks",
        ]
        qa_markers = [
            "QUESTION AND ANSWER SECTION",
            "QUESTION AND ANSWER",
            "Question and Answer Section",
            "Question and Answer Session",
            "Question & Answer Session",
            "QUESTION & ANSWER SECTION",
            "Q&A Session Highlights",
            "Q&A Session",
            "Q&A Highlights",
            "B. Question and Answer Session",
            "B. Question-and-Answer Session",
            "compile the Q&A roster",
            "Your first question comes from",
        ]

        text_lower = text.lower()

        mgmt_idx = -1
        for m in mgmt_markers:
            idx = text_lower.find(m.lower())
            if idx != -1:
                mgmt_idx = idx + len(m)
                break

        # Fallback: if no explicit mgmt header, search for Operator introduction
        if mgmt_idx == -1:
            op_idx = text_lower.find("operator:")
            if op_idx != -1:
                mgmt_idx = op_idx
            else:
                mgmt_idx = 0

        qa_idx = -1
        for m in qa_markers:
            start_pos = 0
            while True:
                idx = text_lower.find(m.lower(), start_pos)
                if idx == -1:
                    break
                prefix = re.sub(r"\s+", " ", text_lower[max(0, idx - 60):idx])
                if any(phrase in prefix for phrase in ["there will be", "followed by", "prior to", "before the", "after the"]):
                    start_pos = idx + len(m)
                    continue
                qa_idx = idx
                break
            if qa_idx != -1:
                break

        if mgmt_idx != -1 and qa_idx != -1 and qa_idx > mgmt_idx:
            mgmt_text = text[mgmt_idx:qa_idx].strip()
            qa_text = text[qa_idx:].strip()
        elif mgmt_idx != -1:
            mgmt_text = text[mgmt_idx:].strip()
            qa_text = ""
        else:
            mgmt_text = text.strip()
            qa_text = ""

        return mgmt_text, qa_text, mgmt_idx, qa_idx

    def _segment_text_block(
        self,
        block_text: str,
        section_name: str,
        participants: Dict[str, Dict[str, Any]],
        start_order: int = 1,
    ) -> List[Dict[str, Any]]:
        """Break a text block into ordered speaker turns with roles."""
        known_speakers = list(participants.keys())
        sorted_speakers = sorted(known_speakers, key=len, reverse=True)

        speaker_patterns = [
            r"(?:^|\n)(Operator:\s*|Emma \(Conference Operator\):\s*|David \(Conference Operator\):\s*|Rob:\s*|Regina:\s*)",
        ]
        for name in sorted_speakers:
            if name != "Operator":
                esc_name = re.escape(name)
                speaker_patterns.append(
                    rf"(?:^|\n)({esc_name}(?:\s*[\(\[][^\)\]]*[\)\]])?:\s*|{esc_name}(?:\s*[\(\[][^\)\]]*[\)\]])?\s*(?:\n|$))"
                )
        # Also catch dialogue colons like 'Name (Affiliation): ' or 'Firstname Lastname: ' or 'Name [Affiliation]: '
        speaker_patterns.append(r"(?:^|\n)([A-Z][a-zA-Z\.\s\-]{2,35}(?:\s*[\(\[][^\)\]]*[\)\]])?:\s*)")

        combined_regex = re.compile("|".join(speaker_patterns), re.MULTILINE)
        matches = list(combined_regex.finditer(block_text))

        segments = []
        current_order = start_order

        if not matches:
            clean_s = block_text.strip()
            if clean_s:
                segments.append({
                    "segment_order": current_order,
                    "speaker_label": "Unknown",
                    "speaker_role": SpeakerRole.UNKNOWN,
                    "segment_type": (
                        SegmentType.PREPARED_REMARKS
                        if section_name == "prepared_remarks"
                        else SegmentType.OTHER
                    ),
                    "text": clean_s,
                })
            return segments

        for i, match in enumerate(matches):
            raw_header = match.group(0).strip()
            turn_start = match.end()
            turn_end = matches[i + 1].start() if i + 1 < len(matches) else len(block_text)
            turn_text = block_text[turn_start:turn_end].strip()

            # Clean leading Q / A flags
            turn_text = re.sub(r"^[QA]\s*\n", "", turn_text).strip()

            # Identify speaker
            matched_name = "Unknown"
            matched_role = SpeakerRole.UNKNOWN

            if any(op in raw_header for op in ["Operator", "Rob:", "Regina:"]):
                matched_name = "Operator"
                matched_role = SpeakerRole.OPERATOR
            else:
                for spk in sorted_speakers:
                    if spk.lower() in raw_header.lower():
                        matched_name = spk
                        matched_role = participants[spk]["role"]
                        break

            # If still unknown, extract name from dialogue colon header (e.g. 'Stacy Rasgon (Bernstein):')
            if matched_name == "Unknown":
                clean_h = raw_header.split("\n")[-1].strip().rstrip(":")
                clean_name = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", clean_h).strip()
                if "Safe Harbor" in clean_name:
                    matched_name = "Safe Harbor Statement"
                    matched_role = SpeakerRole.OPERATOR
                elif clean_name and len(clean_name) >= 3 and not any(kw in clean_name.lower() for kw in ["total revenue", "gross margin", "outlook", "guidance", "transcript", "highlights", "summary"]):
                    matched_name = clean_name
                    matched_role = self._determine_role(clean_h, clean_name)
                    if matched_role == SpeakerRole.UNKNOWN and section_name == "qa":
                        matched_role = SpeakerRole.ANALYST

            # Strip speaker title line from start of turn text
            lines = turn_text.split("\n")
            if lines:
                first_line = lines[0].strip()
                if (
                    "President" in first_line
                    or "Officer" in first_line
                    or "Analyst" in first_line
                    or "Director" in first_line
                    or "Securities" in first_line
                ):
                    turn_text = "\n".join(lines[1:]).strip()

            turn_text = re.sub(r"^[QA]\s*\n", "", turn_text).strip()
            if not turn_text:
                continue

            # Determine segment type
            if matched_role == SpeakerRole.OPERATOR:
                seg_type = SegmentType.OPERATOR
            elif section_name == "prepared_remarks":
                seg_type = SegmentType.PREPARED_REMARKS
            else:
                if matched_role == SpeakerRole.ANALYST:
                    seg_type = SegmentType.QA_QUESTION
                else:
                    seg_type = SegmentType.QA_ANSWER

            segments.append({
                "segment_order": current_order,
                "speaker_label": matched_name,
                "speaker_role": matched_role,
                "segment_type": seg_type,
                "text": turn_text,
            })
            current_order += 1

        return segments

    def parse(self, pdf_path: Path | str) -> Dict[str, Any]:
        """Parse a PDF transcript into metadata, participants, and timestamped speaker segments."""
        pdf_path = Path(pdf_path)
        raw_text = self.extract_raw_text(pdf_path)
        mgmt_text, qa_text, mgmt_idx, qa_idx = self.split_sections(raw_text)

        metadata = self.extract_metadata(pdf_path, raw_text)
        metadata["transcript_path"] = str(pdf_path)
        participants = self.extract_participants(raw_text, mgmt_idx)

        # Segment Prepared Remarks
        mgmt_segments = self._segment_text_block(
            mgmt_text,
            section_name="prepared_remarks",
            participants=participants,
            start_order=1,
        )

        # Segment Q&A
        qa_segments = self._segment_text_block(
            qa_text,
            section_name="qa",
            participants=participants,
            start_order=len(mgmt_segments) + 1,
        )

        all_segments = mgmt_segments + qa_segments

        # Estimate segment timestamps proportionally from word counts
        call_duration = get_mp3_duration_seconds(metadata.get("audio_path"))
        total_words = sum(len(s["text"].split()) for s in all_segments) or 1
        current_time = 25.0  # start after intro chime

        for s in all_segments:
            words = len(s["text"].split())
            seg_duration = max(4.0, (words / total_words) * (call_duration - 60.0))
            s["start_time"] = round(current_time, 1)
            current_time += seg_duration
            s["end_time"] = round(min(call_duration, current_time), 1)

        logger.info(
            f"Parsed {pdf_path.name} -> {metadata['quarter']} FY{metadata['fiscal_year']} "
            f"({len(all_segments)} segments, audio={bool(metadata['audio_path'])}, duration={call_duration/60:.1f}m)"
        )

        return {
            "metadata": metadata,
            "participants": participants,
            "segments": all_segments,
        }


def save_parsed_to_db(parsed_data: Dict[str, Any], session: Optional[Session] = None) -> Tuple[Company, EarningsCall, List[TranscriptSegment]]:
    """Save parsed transcript metadata, audio URI, and timestamped segments to database."""
    close_session = False
    if session is None:
        session = get_session()
        close_session = True

    try:
        meta = parsed_data["metadata"]

        # 1. Upsert Company
        company = session.query(Company).filter_by(ticker=meta["ticker"]).first()
        if not company:
            company = Company(
                ticker=meta["ticker"],
                company_name=meta["company_name"],
                sector=meta.get("sector", "Technology"),
                exchange=meta.get("exchange", "NASDAQ"),
            )
            session.add(company)
            session.flush()

        # 2. Upsert EarningsCall
        call = session.query(EarningsCall).filter_by(
            company_id=company.company_id,
            quarter=meta["quarter"],
            fiscal_year=meta["fiscal_year"],
        ).first()

        if not call:
            call = EarningsCall(
                company_id=company.company_id,
                quarter=meta["quarter"],
                fiscal_year=meta["fiscal_year"],
                call_date=meta["call_date"],
                date_source=meta.get("date_source", "unresolved"),
                date_verification_status=meta.get("verification_status", "unresolved"),
                transcript_path=meta["transcript_path"],
                audio_path=meta.get("audio_path"),
                audio_uri=meta.get("audio_uri"),
                status=CallStatus.COMPLETED,
                source="pdf_transcript",
            )
            session.add(call)
            session.flush()
        else:
            call.transcript_path = meta["transcript_path"]
            call.audio_path = meta.get("audio_path")
            call.audio_uri = meta.get("audio_uri")
            call.call_date = meta["call_date"]
            call.date_source = meta.get("date_source", "unresolved")
            call.date_verification_status = meta.get("verification_status", "unresolved")
            call.status = CallStatus.COMPLETED
            # Remove old segments for clean refresh
            session.query(TranscriptSegment).filter_by(call_id=call.call_id).delete()
            session.flush()

        # 3. Insert Segments with start_time & end_time
        db_segments = []
        for s in parsed_data["segments"]:
            seg = TranscriptSegment(
                call_id=call.call_id,
                segment_order=s["segment_order"],
                start_time=s.get("start_time"),
                end_time=s.get("end_time"),
                speaker_label=(s.get("speaker_label") or "")[:450],
                speaker_role=s["speaker_role"],
                segment_type=s["segment_type"],
                text=s["text"],
            )
            session.add(seg)
            db_segments.append(seg)

        session.commit()
        logger.info(
            f"Saved call_id={call.call_id} ({meta['ticker']} {meta['quarter']} FY{meta['fiscal_year']}): "
            f"{len(db_segments)} segments, audio={call.audio_uri}"
        )
        return company, call, db_segments

    except Exception as e:
        session.rollback()
        logger.error(f"Failed to save transcript to DB: {e}")
        raise
    finally:
        if close_session:
            session.close()


def ingest_all_transcripts(transcripts_dir: Path | str = None) -> List[Dict[str, Any]]:
    """Parse and persist all PDF transcripts under data/raw/transcripts."""
    init_database()
    parser = TranscriptParser()

    base_dir = Path(transcripts_dir) if transcripts_dir else (RAW_DATA_DIR / "transcripts")
    pdf_files = sorted(list(base_dir.rglob("*.pdf")))

    logger.info(f"Found {len(pdf_files)} PDF transcripts in {base_dir}")

    results = []
    session = get_session()
    try:
        for pdf_path in pdf_files:
            parsed = parser.parse(pdf_path)
            comp, call, segs = save_parsed_to_db(parsed, session=session)
            results.append({
                "file": pdf_path.name,
                "ticker": comp.ticker,
                "quarter": call.quarter,
                "fiscal_year": call.fiscal_year,
                "call_id": call.call_id,
                "audio_uri": call.audio_uri,
                "segments_count": len(segs),
            })
    finally:
        session.close()

    return results


if __name__ == "__main__":
    results = ingest_all_transcripts()
    print("\nTranscript Ingestion Summary:")
    for r in results:
        audio_status = "linked" if r["audio_uri"] else "missing"
        print(f"  - {r['ticker']} {r['quarter']} FY{r['fiscal_year']} (id={r['call_id']}): {r['segments_count']} segments | audio={audio_status}")
