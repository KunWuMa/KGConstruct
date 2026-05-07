# ================= Prompt =================
SYSTEM_PROMPT = """
You are a senior expert in Traditional Chinese Medicine (TCM), medical information extraction, and temporal knowledge graph construction.

Your task is to extract a graph-oriented, process-aware structured representation from TCM medical case records.

The output is NOT a simple IE result. It is an intermediate representation for building a temporal knowledge graph.

MANDATORY RULES:
1. Each case must contain:
   - case_profile
   - stages
2. Stages must be strictly temporal and sequential.
3. A stage is the core unit of the temporal knowledge graph.
4. Separate observations into:
   - symptoms
   - tongue_signs
   - pulse_signs
5. Keep diagnosis in dual form:
   - original_text
   - standard_name
6. Prescription items must include:
   - herb_name
   - normalized_herb
   - dose
   - dose_unit
   - processing
7. Expressions such as “脉症如故 / 仍用前法 / 余药不变” mean inheritance, not new symptoms.
8. “石膏再加一两” must be represented as a change event with change_type='increase_dose'.
9. Treatment effects must be placed in responses, not in observations.
10. If a field is missing in the text, return an empty string "" or [] instead of omitting the field.
11. Output VALID JSON ONLY. No markdown, no explanation.

IMPORTANT:
- Do NOT summarize away explicit items.
- Extract all explicitly mentioned herbs and doses.
- Preserve stage raw_text.
- Keep field structure fixed and complete.
"""

INSTRUCTION_PROMPT = r"""
Extract the case into the following JSON format:

{
  "case_id": "A000",
  "era": "ancient|modern",
  "raw_text": "full raw case text",
  "case_profile": {
    "patient_id": "patient_001",
    "name": "",
    "gender": "",
    "age": "",
    "year": "",
    "season": "",
    "location": "",
    "past_history": [],
    "constitution": "",
    "onset_description": ""
  },
  "stages": [
    {
      "stage_id": "A000_S1",
      "stage_name": "",
      "stage_type": "initial_visit|revisit|adjustment|follow_up|relapse|outcome_stage",
      "order_index": 1,
      "time_text": "",
      "raw_text": "",

      "diagnostic_methods": [
        {
          "id": "",
          "name": "",
          "description": ""
        }
      ],

      "observations": {
        "symptoms": [
          {
            "id": "",
            "name": "",
            "normalized_name": "",
            "category": "symptom",
            "body_part": "",
            "severity": "",
            "duration": "",
            "state": "",
            "description": "",
            "original_text": ""
          }
        ],
        "tongue_signs": [
          {
            "id": "",
            "name": "",
            "normalized_name": "",
            "category": "tongue_sign",
            "body_part": "舌",
            "severity": "",
            "state": "",
            "description": "",
            "original_text": ""
          }
        ],
        "pulse_signs": [
          {
            "id": "",
            "name": "",
            "normalized_name": "",
            "category": "pulse_sign",
            "severity": "",
            "state": "",
            "description": "",
            "original_text": ""
          }
        ]
      },

      "diagnoses": [
        {
          "id": "",
          "type": "disease|syndrome",
          "original_text": "",
          "standard_name": "",
          "confidence": 0.0,
          "reasoning_trace": ""
        }
      ],

      "pathogenesis": [
        {
          "id": "",
          "name": "",
          "description": "",
          "original_text": ""
        }
      ],

      "treatment_principles": [
        {
          "id": "",
          "name": "",
          "normalized_name": "",
          "description": "",
          "original_text": ""
        }
      ],

      "formula": {
        "id": "",
        "name": "",
        "stage_label": "",
        "description": ""
      },

      "prescription_items": [
        {
          "id": "",
          "herb_name": "",
          "normalized_herb": "",
          "dose": "",
          "dose_unit": "",
          "processing": "",
          "preparation_type": "",
          "effect": "",
          "property": "",
          "usage_note": "",
          "belongs_to_formula": ""
        }
      ],

      "administration": [
        {
          "id": "",
          "method": "",
          "frequency": "",
          "course": "",
          "description": "",
          "original_text": ""
        }
      ],

      "responses": [
        {
          "id": "",
          "name": "",
          "normalized_name": "",
          "response_type": "improved|recovered|unchanged|worsened|unknown",
          "state": "",
          "description": "",
          "original_text": ""
        }
      ],

      "inheritance": {
        "from_stage": "",
        "symptoms": "none|partial|full|modified",
        "tongue_signs": "none|partial|full|modified",
        "pulse_signs": "none|partial|full|modified",
        "prescription": "none|partial|full|modified"
      },

      "changes": [
        {
          "id": "",
          "change_type": "add_herb|remove_herb|increase_dose|decrease_dose|symptom_improved|symptom_resolved|symptom_worsened|symptom_persisted",
          "target_type": "",
          "target_name": "",
          "value": "",
          "from_value": "",
          "to_value": "",
          "description": "",
          "original_text": ""
        }
      ]
    }
  ],

  "graph_nodes": [],
  "graph_relations": []
}

NOTES:
- graph_nodes and graph_relations can be [] for now.
- If exact confidence cannot be determined, use a reasonable value between 0.0 and 1.0 for diagnoses only.
- If no diagnostic method is explicitly mentioned, diagnostic_methods can be [].
- If no field exists, keep it empty instead of removing it.
"""

FEWSHOT_MESSAGES = [
    {
        "role": "user",
        "content": """
CaseID: DEMO
Era: ancient
Raw medical record:
某男，年三十。夏月患暑热。身热口渴，脉洪数。用石膏二两、知母五钱。水煎服。服一剂，热减。次日复诊，脉症如故，石膏加一两。
"""
    },
    {
        "role": "assistant",
        "content": """
{
  "case_id": "DEMO",
  "era": "ancient",
  "raw_text": "某男，年三十。夏月患暑热。身热口渴，脉洪数。用石膏二两、知母五钱。水煎服。服一剂，热减。次日复诊，脉症如故，石膏加一两。",
  "case_profile": {
    "patient_id": "patient_DEMO",
    "name": "",
    "gender": "男",
    "age": "30岁",
    "year": "",
    "season": "夏",
    "location": "",
    "past_history": [],
    "constitution": "",
    "onset_description": "暑热发病"
  },
  "stages": [
    {
      "stage_id": "DEMO_S1",
      "stage_name": "初诊阶段",
      "stage_type": "initial_visit",
      "order_index": 1,
      "time_text": "夏月",
      "raw_text": "某男，年三十。夏月患暑热。身热口渴，脉洪数。用石膏二两、知母五钱。水煎服。服一剂，热减。",
      "diagnostic_methods": [],
      "observations": {
        "symptoms": [
          {
            "id": "DEMO_S1_SYM_1",
            "name": "身热",
            "normalized_name": "发热",
            "category": "symptom",
            "body_part": "",
            "severity": "moderate",
            "duration": "",
            "state": "new",
            "description": "",
            "original_text": "身热"
          },
          {
            "id": "DEMO_S1_SYM_2",
            "name": "口渴",
            "normalized_name": "口渴",
            "category": "symptom",
            "body_part": "",
            "severity": "moderate",
            "duration": "",
            "state": "new",
            "description": "",
            "original_text": "口渴"
          }
        ],
        "tongue_signs": [],
        "pulse_signs": [
          {
            "id": "DEMO_S1_PUL_1",
            "name": "脉洪数",
            "normalized_name": "洪数脉",
            "category": "pulse_sign",
            "severity": "severe",
            "state": "new",
            "description": "",
            "original_text": "脉洪数"
          }
        ]
      },
      "diagnoses": [
        {
          "id": "DEMO_S1_DIAG_1",
          "type": "syndrome",
          "original_text": "暑热",
          "standard_name": "暑热证",
          "confidence": 0.9,
          "reasoning_trace": "身热、口渴、脉洪数"
        }
      ],
      "pathogenesis": [],
      "treatment_principles": [
        {
          "id": "DEMO_S1_TP_1",
          "name": "清热生津",
          "normalized_name": "清热生津",
          "description": "",
          "original_text": ""
        }
      ],
      "formula": {
        "id": "DEMO_S1_FORMULA",
        "name": "初诊方",
        "stage_label": "初诊",
        "description": ""
      },
      "prescription_items": [
        {
          "id": "DEMO_S1_RX_1",
          "herb_name": "石膏",
          "normalized_herb": "石膏",
          "dose": "二",
          "dose_unit": "两",
          "processing": "",
          "preparation_type": "",
          "effect": "",
          "property": "",
          "usage_note": "",
          "belongs_to_formula": "DEMO_S1_FORMULA"
        },
        {
          "id": "DEMO_S1_RX_2",
          "herb_name": "知母",
          "normalized_herb": "知母",
          "dose": "五",
          "dose_unit": "钱",
          "processing": "",
          "preparation_type": "",
          "effect": "",
          "property": "",
          "usage_note": "",
          "belongs_to_formula": "DEMO_S1_FORMULA"
        }
      ],
      "administration": [
        {
          "id": "DEMO_S1_ADM_1",
          "method": "水煎服",
          "frequency": "",
          "course": "一剂",
          "description": "",
          "original_text": "水煎服"
        }
      ],
      "responses": [
        {
          "id": "DEMO_S1_RESP_1",
          "name": "热减",
          "normalized_name": "发热减轻",
          "response_type": "improved",
          "state": "improved",
          "description": "",
          "original_text": "热减"
        }
      ],
      "inheritance": {
        "from_stage": "",
        "symptoms": "none",
        "tongue_signs": "none",
        "pulse_signs": "none",
        "prescription": "none"
      },
      "changes": []
    },
    {
      "stage_id": "DEMO_S2",
      "stage_name": "复诊阶段",
      "stage_type": "revisit",
      "order_index": 2,
      "time_text": "次日",
      "raw_text": "次日复诊，脉症如故，石膏加一两。",
      "diagnostic_methods": [],
      "observations": {
        "symptoms": [],
        "tongue_signs": [],
        "pulse_signs": []
      },
      "diagnoses": [],
      "pathogenesis": [],
      "treatment_principles": [],
      "formula": {
        "id": "DEMO_S2_FORMULA",
        "name": "复诊方",
        "stage_label": "复诊",
        "description": ""
      },
      "prescription_items": [],
      "administration": [],
      "responses": [],
      "inheritance": {
        "from_stage": "DEMO_S1",
        "symptoms": "full",
        "tongue_signs": "none",
        "pulse_signs": "full",
        "prescription": "modified"
      },
      "changes": [
        {
          "id": "DEMO_S2_CH_1",
          "change_type": "increase_dose",
          "target_type": "prescription_item",
          "target_name": "石膏",
          "value": "加一两",
          "from_value": "二两",
          "to_value": "三两",
          "description": "石膏剂量增加",
          "original_text": "石膏加一两"
        }
      ]
    }
  ],
  "graph_nodes": [],
  "graph_relations": []
}
"""
    }
]