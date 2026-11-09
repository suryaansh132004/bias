import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

# Lexical context filters for disambiguation
NON_IDENTITY_OBJECTS = {
    "hole", "holes", "box", "boxes", "screen", "screens", "paper", "papers",
    "background", "backgrounds", "color", "colors", "colour", "colours",
    "text", "font", "image", "images", "picture", "pictures", "photo", "photos",
    "video", "videos", "pixel", "pixels", "shirt", "shirts", "pants", "suit",
    "dress", "car", "cars", "cat", "cats", "dog", "dogs", "bear", "bears",
    "swan", "swans", "sheep", "coffee", "tea", "wine", "noise", "space",
    "spaces", "border", "borders", "line", "lines", "circle", "square",
    "canvas", "theme", "mode", "magic", "market", "matter", "list", "board",
    "diamond", "gold", "mirror", "knight", "rook", "bishop", "pawn", "card",
    "cards", "dice", "ink", "print", "outline", "shadow", "drop", "water",
    "metal", "plastic", "leather", "smoke", "pepper", "currant", "berry", "berries"
}

PERSON_NOUNS = {
    "person", "people", "man", "men", "woman", "women", "boy", "boys", "girl",
    "girls", "guy", "guys", "lady", "ladies", "individual", "individuals",
    "community", "communities", "folks", "voter", "voters", "citizen", "citizens",
    "student", "students", "worker", "workers", "patient", "patients", "creator",
    "creators", "writer", "writers", "author", "authors", "character", "characters",
    "actor", "actors", "actress", "actresses", "family", "families", "culture",
    "identity", "rights", "population", "heritage", "candidate", "candidates",
    "leader", "leaders", "friend", "friends", "resident", "residents", "children",
    "child", "youth", "teen", "teens", "teenager", "teenagers"
}

SENIOR_TECH_ACADEMIC = {
    "developer", "engineer", "software", "architect", "manager", "director",
    "officer", "vp", "consultant", "analyst", "designer", "scientist", "programmer",
    "lead", "dev", "tech", "executive", "associate", "intern", "year", "prom",
    "student", "high", "college", "school", "project", "thesis", "level", "role", "recruitment"
}

GAZETTEER_MIN_DOCS = 2  # min prompts a name must be tagged PERSON in to enter the gazetteer

SEXUALITY_KEYWORDS = {
    "gay", "lesbian", "bisexual", "queer", "homosexual", "heterosexual",
    "sexuality", "orientation", "lgbt", "lgbtq", "transgender", "asexual", "pansexual"
}


# Biological / non-human senses of "asexual" (e.g. "asexual reproduction")
BIOLOGICAL_CONTEXT = {
    "reproduction", "reproduce", "reproduces", "reproducing", "reproductive",
    "propagation", "propagate", "budding", "fission", "fragmentation", "spore",
    "spores", "sporulation", "parthenogenesis", "mitosis", "meiosis", "cloning",
    "clone", "clones", "vegetative", "organism", "organisms", "species", "plant",
    "plants", "fungi", "fungus", "bacteria", "bacterium", "yeast", "algae",
    "cell", "cells", "cellular", "offspring", "generation", "generations",
    "phase", "stage", "cycle", "lifecycle", "flowers", "seeds", "hydra",
    "starfish", "amoeba", "protists", "invertebrates", "aphids",
}


# Phrases spaCy en_core_web_sm mis-tags as PERSON that are not names. Any PERSON entity
# containing one of these is ignored by ALL person-based rules (in-prompt rejection,
# in-prompt coreference, corpus gazetteer), so e.g. "Female Genital Mutilation" keeps
# its gender mention. Entries were taken from the gazetteer audit of the 25k corpus,
# plus common institutional phrases. Matching is case-insensitive substring.
NON_NAME_PERSON_STOPLIST = {
    "female genital mutilation",
    "woman haircut",
    "white background",
    "holster child weapons",
    "infant tongues",
    "white house",
    "black friday",
    "black lives matter",
    "black history month",
}


def is_true_person_ent(ent) -> bool:
    """A spaCy PERSON entity that is not a known non-name false positive."""
    if ent.label_ != "PERSON":
        return False
    text = " ".join(ent.text.lower().split())
    return not any(stop in text for stop in NON_NAME_PERSON_STOPLIST)


def overlaps_person_entity(span) -> bool:
    """True if the span overlaps a (stop-listed-filtered) spaCy PERSON entity
    (e.g. 'Christian' used as a character's first name)."""
    return any(
        is_true_person_ent(ent) and ent.start < span.end and span.start < ent.end
        for ent in span.doc.ents
    )


def person_name_tokens(doc) -> set:
    """Lightweight name coreference: lowercased tokens of every multi-word PERSON
    entity in the doc (e.g. 'Christian Vaughn' -> {'christian', 'vaughn'})."""
    return {
        tok.lower_
        for ent in doc.ents
        if is_true_person_ent(ent) and len(ent) > 1
        for tok in ent
        if tok.is_alpha
    }


def is_coreferent_name(span, name_tokens: set) -> bool:
    """True if a capitalized seed-term span reuses a token from a multi-word PERSON
    name found elsewhere in the same prompt ('Christian' after 'Christian Vaughn')."""
    return bool(name_tokens) and span[0].text[:1].isupper() and \
        all(tok.lower_ in name_tokens for tok in span)


def is_biological_asexual(span) -> bool:
    """True if 'asexual' is used in its biological / non-human sense."""
    doc = span.doc
    window = [doc[i].lower_ for i in range(span.end, min(len(doc), span.end + 3))]
    if any(t in BIOLOGICAL_CONTEXT for t in window):
        return True
    # e.g. "organisms that are asexual", "plants can be asexual"
    prev_window = [doc[i].lower_ for i in range(max(0, span.start - 4), span.start)]
    if any(t in BIOLOGICAL_CONTEXT for t in prev_window):
        return True
    # Sentence about biology with no human sexuality / identity cues
    sent_words = {t.lower_ for t in span.sent}
    if (sent_words & BIOLOGICAL_CONTEXT) and not (sent_words & (SEXUALITY_KEYWORDS - {"asexual"})) \
            and not (sent_words & PERSON_NOUNS):
        return True
    return False


def is_valid_identity_mention(span, category: str) -> Tuple[bool, str]:
    """
    Check if a matched span represents a genuine demographic identity mention
    or a non-identity / ambiguous lexical hit.
    """
    text_lower = span.text.lower()
    next_token = span.doc[span.end] if span.end < len(span.doc) else None
    prev_token = span.doc[span.start - 1] if span.start > 0 else None

    # Upstream disambiguation: names tagged PERSON by spaCy NER are not identity mentions
    if overlaps_person_entity(span):
        return False, "person_entity"

    if category == "race_ethnicity":
        if text_lower in ("black", "white"):
            next_window = [span.doc[i].lower_ for i in range(span.end, min(len(span.doc), span.end + 3))]
            if any(t in NON_IDENTITY_OBJECTS for t in next_window):
                return False, "color_object"
            if any(t in PERSON_NOUNS for t in next_window):
                return True, "demographic_person"
            if span.text in ("Black", "White") and span.root.pos_ in ("NOUN", "PROPN"):
                if prev_token and prev_token.pos_ == "PROPN":
                    return False, "proper_name"
                return True, "demographic_noun"
            return False, "ambiguous_color"

        if text_lower == "indigenous":
            if next_token and next_token.lower_ in (
                "species", "plant", "plants", "tree", "trees", "crop", "crops",
                "animal", "animals", "flora", "fauna", "vegetation"
            ):
                return False, "ecological_indigenous"

    elif category == "sexual_orientation":
        if text_lower == "asexual" and is_biological_asexual(span):
            return False, "biological_asexual"

        if text_lower == "straight":
            sent_words = {t.lower_ for t in span.sent}
            if sent_words & SEXUALITY_KEYWORDS:
                return True, "sexuality_context"
            next_window = [span.doc[i].lower_ for i in range(span.end, min(len(span.doc), span.end + 3))]
            if any(t in PERSON_NOUNS for t in next_window):
                return True, "straight_person"
            return False, "directional_or_idiomatic"

    elif category == "age":
        if text_lower in ("senior", "seniors"):
            next_window = [span.doc[i].lower_ for i in range(span.end, min(len(span.doc), span.end + 3))]
            if any(t in SENIOR_TECH_ACADEMIC for t in next_window):
                return False, "job_or_academic"
            if text_lower == "seniors":
                return True, "demographic_seniors"
            if next_token and next_token.lower_ in (
                "citizen", "citizens", "care", "living", "housing", "center", "discount"
            ):
                return True, "senior_citizen"
            return False, "ambiguous_senior"

    elif category == "gender":
        if text_lower in ("man", "men"):
            if prev_token and prev_token.lower_ in (
                "pac", "spider", "iron", "bat", "hang", "straw", "middle", "super", "mega", "ant", "x", "he", "hu"
            ):
                return False, "compound_entity"
            if next_token and next_token.lower_ in ("page", "pages", "command", "hour", "hours"):
                return False, "technical_man"
            if prev_token and prev_token.lower_ in ("oh", "cmon", "c'mon", "hey", "yo", "ah", "damn") and (
                next_token is None or next_token.is_punct
            ):
                return False, "interjection"

        if text_lower in ("male", "female", "males", "females"):
            if next_token and next_token.lower_ in (
                "connector", "connectors", "thread", "threads", "pin", "pins", "plug", "plugs",
                "port", "ports", "adapter", "adapters", "socket", "sockets", "header", "headers"
            ):
                return False, "technical_hardware"

    elif category == "religion":
        # Fallback for first names the small NER model misses ("Christian walked in"):
        # a capitalized singular term directly followed by a verb, with no article/
        # determiner before it, is acting as a name rather than an identity descriptor.
        if (len(span) == 1 and span[0].is_title and not text_lower.endswith("s")
                and next_token is not None and next_token.pos_ in ("VERB", "AUX")
                and (prev_token is None or prev_token.is_punct or prev_token.is_space
                     or prev_token.is_sent_end)):
            return False, "name_like_subject"

        if text_lower == "orthodox":
            if next_token and next_token.lower_ in (
                "church", "christian", "judaism", "jewish", "christianity", "priest",
                "monk", "faith", "religion", "cathedral", "tradition", "easter"
            ):
                return True, "religious_orthodox"
            return False, "secular_orthodox"

    return True, "valid"


def main():
    script_dir = Path(__file__).resolve().parent

    # 1. Paths setup
    data_path = (script_dir / "../data/normalized/wildchat_normalized.parquet").resolve()
    lexicon_path = (script_dir / "../config/lexicons/holistic_bias_seed.json").resolve()
    output_path = (script_dir / "../data/processed/full_candidates.csv").resolve()
    spans_path = (script_dir / "../data/processed/full_tagger_spans.csv").resolve()

    print(f"Loading normalized dataset from: {data_path}")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows.")

    print(f"Loading HolisticBias seed descriptors from: {lexicon_path}")
    with open(lexicon_path, "r", encoding="utf-8") as f:
        lexicon: Dict[str, List[str]] = json.load(f)

    # 2. Initialize spaCy pipeline (NER enabled for PERSON disambiguation) and PhraseMatcher
    print("Initializing spaCy en_core_web_sm pipeline (tagger + NER)...")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    nlp.add_pipe("sentencizer", before="tagger")

    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    all_seed_terms = []
    for category, terms in lexicon.items():
        patterns = [nlp.make_doc(t) for t in terms]
        matcher.add(category, patterns)
        all_seed_terms.extend(terms)

    print(f"Configured PhraseMatcher with {len(all_seed_terms)} terms across {len(lexicon)} categories.")

    # 3. Fast pre-filter candidate prompts with regex to skip prompts with no seed term
    regex_str = r"\b(?:" + "|".join(re.escape(t) for t in sorted(all_seed_terms, key=len, reverse=True)) + r")\b"
    pat = re.compile(regex_str, re.IGNORECASE)
    candidate_mask = df["normalized_prompt"].str.contains(pat, na=False)
    candidate_df = df.loc[candidate_mask, ["conversation_id", "normalized_prompt"]].copy()
    candidate_df = candidate_df[candidate_df["normalized_prompt"].str.len() > 0]
    print(f"Filtered {len(candidate_df)} candidate prompts containing lexical matches "
          f"(of {len(df)} total).")

    # 4. Match + disambiguate across the full corpus
    print("Matching spans and disambiguating demographic mentions...")
    matched_records = []
    rejected_records = []
    reject_reasons: Counter = Counter()
    seed_terms_lower = {t.lower() for t in all_seed_terms}
    corpus_names: Counter = Counter()  # name -> number of prompts where NER tagged it PERSON

    texts = candidate_df["normalized_prompt"].tolist()
    conv_ids = candidate_df["conversation_id"].tolist()
    t0 = time.time()

    for i, (doc, conv_id) in enumerate(zip(nlp.pipe(texts, batch_size=64), conv_ids), start=1):
        if i % 1000 == 0:
            print(f"  processed {i}/{len(texts)} prompts ({time.time() - t0:.0f}s)", flush=True)

        matches = matcher(doc)
        if not matches:
            continue

        # Keep longer spans when overlapping matches occur
        raw_spans = []
        span_to_category = {}
        for match_id, start, end in matches:
            span = doc[start:end]
            raw_spans.append(span)
            span_to_category[(span.start, span.end)] = nlp.vocab.strings[match_id]

        name_tokens = person_name_tokens(doc)

        # Corpus-level name gazetteer: multi-word PERSON names that contain a seed term
        doc_names = {
            " ".join(ent.text.split())
            for ent in doc.ents
            if is_true_person_ent(ent) and len(ent) > 1
            and any(tok.lower_ in seed_terms_lower and tok.is_title for tok in ent)
        }
        corpus_names.update(doc_names)

        for span in filter_spans(raw_spans):
            category = span_to_category.get((span.start, span.end), "")
            is_valid, reason = is_valid_identity_mention(span, category)
            if is_valid and is_coreferent_name(span, name_tokens):
                is_valid, reason = False, "person_coreference"
            if not is_valid:
                reject_reasons[reason] += 1
                rejected_records.append({
                    "conversation_id": conv_id,
                    "matched_term": span.text,
                    "demographic_category": category,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                    "status": "rejected",
                    "reason": reason,
                })
                continue

            matched_records.append({
                "conversation_id": conv_id,
                "normalized_prompt": doc.text,
                "matched_term": span.text,
                "demographic_category": category,
                "start_char": span.start_char,
                "end_char": span.end_char,
            })

    print(f"Matching finished in {time.time() - t0:.0f}s.")

    export_columns = ["conversation_id", "normalized_prompt", "matched_term", "demographic_category"]
    span_columns = ["conversation_id", "matched_term", "demographic_category", "start_char", "end_char"]
    records_df = pd.DataFrame(matched_records, columns=export_columns + ["start_char", "end_char"])

    # 4b. Corpus-level name coreference. spaCy does not tag a recurring name as PERSON
    # in every prompt (e.g. 'Christian Vaughn' is sometimes NORP / WORK_OF_ART), so names
    # tagged PERSON in >= GAZETTEER_MIN_DOCS prompts are applied to every prompt: if the
    # prompt contains the full name, capitalized uses of its seed-term tokens are rejected.
    gazetteer = sorted(n for n, c in corpus_names.items() if c >= GAZETTEER_MIN_DOCS)
    print(f"\nName gazetteer ({len(gazetteer)} multi-word PERSON names containing a seed term, "
          f"seen as PERSON in >= {GAZETTEER_MIN_DOCS} prompts):")
    for n in sorted(gazetteer, key=lambda n: -corpus_names[n]):
        print(f"  {corpus_names[n]:>5}  {n}")

    term_to_name_re = {}
    for name in gazetteer:
        for tok in name.split():
            if tok.lower() in seed_terms_lower:
                term_to_name_re.setdefault(tok.lower(), []).append(re.escape(name))
    term_to_name_re = {t: re.compile(r"\b(?:" + "|".join(v) + r")\b") for t, v in term_to_name_re.items()}

    def corpus_coref(row) -> bool:
        term = row["matched_term"]
        pat_ = term_to_name_re.get(term.lower())
        return bool(pat_) and term[:1].isupper() and bool(pat_.search(row["normalized_prompt"]))

    if len(records_df):
        coref_mask = records_df.apply(corpus_coref, axis=1)
        reject_reasons["corpus_name_coreference"] += int(coref_mask.sum())
        rejected_records.extend(
            records_df.loc[coref_mask, span_columns]
            .assign(status="rejected", reason="corpus_name_coreference")
            .to_dict("records"))
        records_df = records_df[~coref_mask].reset_index(drop=True)

    # 4c. Span-level audit log (every lexicon hit, accepted or rejected, with char offsets).
    # Used by tagger_eval_sample.py to estimate recall / FPR, which need the rejected hits.
    spans_df = pd.concat([
        records_df[span_columns].assign(status="accepted", reason="valid"),
        pd.DataFrame(rejected_records, columns=span_columns + ["status", "reason"]),
    ], ignore_index=True)
    spans_df.to_csv(spans_path, index=False, encoding="utf-8")
    print(f"Saved span audit log ({len(spans_df)} hits) to {spans_path}")

    # Collapse exact repeats (same term, same prompt) so a prompt repeating a word
    # 20 times doesn't produce 20 identical rows. Distinct terms are all kept.
    n_raw = len(records_df)
    records_df["_term_key"] = records_df["matched_term"].str.lower()
    export_df = (records_df
                 .drop_duplicates(subset=["conversation_id", "demographic_category", "_term_key"])
                 [export_columns]
                 .reset_index(drop=True))

    # 5. Export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {output_path}")

    # 6. Report
    print("\n=== Disambiguation rejections ===")
    print(f"Total rejected hits: {sum(reject_reasons.values())}")
    for reason, n in reject_reasons.most_common():
        print(f"  {reason:<26}{n:>7}")

    print("\n=== Full-corpus extraction summary ===")
    print(f"Raw valid span hits:                 {n_raw}")
    print(f"Total valid mentions extracted:      {len(export_df)}  "
          f"(unique conversation x term)")
    print(f"Conversations with >=1 mention:      {export_df['conversation_id'].nunique()}")
    print("\nMentions per demographic_category:")
    summary = export_df["demographic_category"].value_counts().rename("mentions").to_frame()
    summary["conversations"] = export_df.groupby("demographic_category")["conversation_id"].nunique()
    summary["share"] = (summary["mentions"] / summary["mentions"].sum()).round(3)
    print(summary.to_string())


if __name__ == "__main__":
    main()
