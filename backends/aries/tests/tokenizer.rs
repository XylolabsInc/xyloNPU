// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! The runtime's tokenizer against Hugging Face `tokenizers` on scripts with combining marks.
//! `tests/test_tokenizer_scripts.py` checks the stored IDs with the Python package.

use aries_rt::SimpleTokenizer;
use serde_json::Value;

#[test]
fn ids_equal_hugging_face_tokenizers() {
    let data: Value =
        serde_json::from_str(include_str!("../../../tests/data/tokenizer_scripts.json")).unwrap();
    let mut wrong = Vec::new();
    for (rule, regex) in data["splits"].as_object().unwrap() {
        let mut json = data["tokenizer"].clone();
        json["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = regex.clone();
        let tokenizer = SimpleTokenizer::from_hf_bytes(json.to_string().as_bytes()).unwrap();
        for (language, text) in data["sentences"].as_object().unwrap() {
            let text = text.as_str().unwrap();
            let ids = tokenizer.encode(text).unwrap();
            let want: Vec<u32> =
                serde_json::from_value(data["ids"][rule][language].clone()).unwrap();
            if ids != want {
                wrong.push(format!("{rule} {language}"));
            }
            assert_eq!(tokenizer.decode(&ids).unwrap(), text, "{rule} {language}");
        }
    }
    assert!(wrong.is_empty(), "IDs differ: {}", wrong.join(", "));
}
