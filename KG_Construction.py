import json
import os
import re
import time
import logging
from datetime import datetime
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional, Any
import jsonschema

# ================= 配置 =================
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not DEEPSEEK_API_KEY:
    raise ValueError("请先设置环境变量 DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

MODEL_CONFIG = {
    "model": "deepseek-reason",   # 可改成 deepseek-chat
    "temperature": 0.3,
    "top_p": 0.1,
    "stream": False
}

INPUT_FILES = ["ancient.json", "modern.json"]
OUTPUT_ANCIENT = "output_ancient_graph_schema.json"
OUTPUT_MODERN = "output_modern_graph_schema.json"
FAILED_CASES = "failed_cases_graph_schema.json"
LOG_FILE = f"extraction_graph_schema_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

MAX_WORKERS = 10
BATCH_SIZE = 10
REQUEST_TIMEOUT = 1000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [Thread:%(thread)d] - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ================= JSON Schema =================
EXTRACTION_SCHEMA = {
    "type": "object",
    "required": ["case_id", "era", "raw_text", "case_profile", "stages"],
    "properties": {
        "case_id": {"type": "string"},
        "era": {"type": "string", "enum": ["ancient", "modern"]},
        "raw_text": {"type": "string"},
        "case_profile": {
            "type": "object",
            "required": [
                "patient_id", "name", "gender", "age", "year", "season",
                "location", "past_history", "constitution", "onset_description"
            ],
            "properties": {
                "patient_id": {"type": "string"},
                "name": {"type": "string"},
                "gender": {"type": "string"},
                "age": {"type": "string"},
                "year": {"type": "string"},
                "season": {"type": "string"},
                "location": {"type": "string"},
                "past_history": {"type": "array"},
                "constitution": {"type": "string"},
                "onset_description": {"type": "string"}
            }
        },
        "stages": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "stage_id", "stage_name", "stage_type", "order_index",
                    "time_text", "raw_text", "diagnostic_methods",
                    "observations", "diagnoses", "pathogenesis",
                    "treatment_principles", "formula", "prescription_items",
                    "administration", "responses", "inheritance", "changes"
                ],
                "properties": {
                    "stage_id": {"type": "string"},
                    "stage_name": {"type": "string"},
                    "stage_type": {"type": "string"},
                    "order_index": {"type": "integer"},
                    "time_text": {"type": "string"},
                    "raw_text": {"type": "string"},

                    "diagnostic_methods": {"type": "array"},
                    "observations": {
                        "type": "object",
                        "required": ["symptoms", "tongue_signs", "pulse_signs"],
                        "properties": {
                            "symptoms": {"type": "array"},
                            "tongue_signs": {"type": "array"},
                            "pulse_signs": {"type": "array"}
                        }
                    },
                    "diagnoses": {"type": "array"},
                    "pathogenesis": {"type": "array"},
                    "treatment_principles": {"type": "array"},
                    "formula": {"type": "object"},
                    "prescription_items": {"type": "array"},
                    "administration": {"type": "array"},
                    "responses": {"type": "array"},
                    "inheritance": {"type": "object"},
                    "changes": {"type": "array"}
                }
            }
        },
        "graph_nodes": {"type": "array"},
        "graph_relations": {"type": "array"}
    }
}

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

# ================= 工具函数 =================
def clean_json_response(text: str) -> str:
    """清理 LLM 输出，提取 JSON"""
    text = re.sub(r"```json|```", "", text).strip()
    matches = re.findall(r"\{.*\}", text, re.DOTALL)
    return max(matches, key=len) if matches else text


def validate_json(data: Dict, schema: Dict) -> Tuple[bool, str]:
    """验证 JSON 是否符合 Schema"""
    try:
        jsonschema.validate(instance=data, schema=schema)
        return True, ""
    except jsonschema.exceptions.ValidationError as e:
        return False, str(e)


def safe_str(v: Any) -> str:
    return "" if v is None else str(v)


def normalize_entity_list(items: List[Dict], required_fields: Dict[str, Any]) -> List[Dict]:
    """为列表中的对象补齐字段"""
    normalized = []
    for idx, item in enumerate(items or []):
        if not isinstance(item, dict):
            item = {}
        new_item = dict(required_fields)
        new_item.update(item)
        normalized.append(new_item)
    return normalized


def normalize_case_schema(data: Dict) -> Dict:
    """
    对模型输出进行后处理，补齐固定字段结构
    """
    case_id = safe_str(data.get("case_id", ""))
    era = safe_str(data.get("era", ""))
    raw_text = safe_str(data.get("raw_text", ""))

    if not raw_text and isinstance(data.get("raw_text"), str):
        raw_text = data["raw_text"]

    case_profile_default = {
        "patient_id": f"patient_{case_id}" if case_id else "",
        "name": "",
        "gender": "",
        "age": "",
        "year": "",
        "season": "",
        "location": "",
        "past_history": [],
        "constitution": "",
        "onset_description": ""
    }
    case_profile = data.get("case_profile", {})
    if not isinstance(case_profile, dict):
        case_profile = {}
    cp = dict(case_profile_default)
    cp.update(case_profile)
    if not cp.get("patient_id"):
        cp["patient_id"] = f"patient_{case_id}" if case_id else ""

    stages = data.get("stages", [])
    if not isinstance(stages, list):
        stages = []

    normalized_stages = []
    for i, stage in enumerate(stages, start=1):
        if not isinstance(stage, dict):
            stage = {}

        stage_id = stage.get("stage_id") or f"{case_id}_S{i}"
        formula_id = f"{stage_id}_FORMULA"

        stage_default = {
            "stage_id": stage_id,
            "stage_name": "",
            "stage_type": "",
            "order_index": i,
            "time_text": "",
            "raw_text": "",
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
                "id": formula_id,
                "name": "",
                "stage_label": "",
                "description": ""
            },
            "prescription_items": [],
            "administration": [],
            "responses": [],
            "inheritance": {
                "from_stage": "",
                "symptoms": "none",
                "tongue_signs": "none",
                "pulse_signs": "none",
                "prescription": "none"
            },
            "changes": []
        }

        stage_norm = dict(stage_default)
        stage_norm.update(stage)

        # observations
        obs = stage_norm.get("observations", {})
        if not isinstance(obs, dict):
            obs = {}
        obs_default = {"symptoms": [], "tongue_signs": [], "pulse_signs": []}
        obs_norm = dict(obs_default)
        obs_norm.update(obs)

        symptom_fields = {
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
        tongue_fields = {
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
        pulse_fields = {
            "id": "",
            "name": "",
            "normalized_name": "",
            "category": "pulse_sign",
            "severity": "",
            "state": "",
            "description": "",
            "original_text": ""
        }

        obs_norm["symptoms"] = normalize_entity_list(obs_norm.get("symptoms", []), symptom_fields)
        obs_norm["tongue_signs"] = normalize_entity_list(obs_norm.get("tongue_signs", []), tongue_fields)
        obs_norm["pulse_signs"] = normalize_entity_list(obs_norm.get("pulse_signs", []), pulse_fields)

        # auto fill ids for observations
        for j, item in enumerate(obs_norm["symptoms"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_SYM_{j}"
        for j, item in enumerate(obs_norm["tongue_signs"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_TONG_{j}"
        for j, item in enumerate(obs_norm["pulse_signs"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_PUL_{j}"

        stage_norm["observations"] = obs_norm

        # diagnoses
        diag_fields = {
            "id": "",
            "type": "",
            "original_text": "",
            "standard_name": "",
            "confidence": 0.0,
            "reasoning_trace": ""
        }
        stage_norm["diagnoses"] = normalize_entity_list(stage_norm.get("diagnoses", []), diag_fields)
        for j, item in enumerate(stage_norm["diagnoses"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_DIAG_{j}"

        # pathogenesis
        patho_fields = {
            "id": "",
            "name": "",
            "description": "",
            "original_text": ""
        }
        stage_norm["pathogenesis"] = normalize_entity_list(stage_norm.get("pathogenesis", []), patho_fields)
        for j, item in enumerate(stage_norm["pathogenesis"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_PATHO_{j}"

        # treatment principles
        tp_fields = {
            "id": "",
            "name": "",
            "normalized_name": "",
            "description": "",
            "original_text": ""
        }
        stage_norm["treatment_principles"] = normalize_entity_list(stage_norm.get("treatment_principles", []), tp_fields)
        for j, item in enumerate(stage_norm["treatment_principles"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_TP_{j}"

        # formula
        formula = stage_norm.get("formula", {})
        if not isinstance(formula, dict):
            formula = {}
        formula_default = {
            "id": formula_id,
            "name": "",
            "stage_label": "",
            "description": ""
        }
        formula_norm = dict(formula_default)
        formula_norm.update(formula)
        if not formula_norm["id"]:
            formula_norm["id"] = formula_id
        stage_norm["formula"] = formula_norm

        # prescription items
        rx_fields = {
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
            "belongs_to_formula": formula_norm["id"]
        }
        stage_norm["prescription_items"] = normalize_entity_list(stage_norm.get("prescription_items", []), rx_fields)
        for j, item in enumerate(stage_norm["prescription_items"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_RX_{j}"
            if not item["belongs_to_formula"]:
                item["belongs_to_formula"] = formula_norm["id"]

        # administration
        adm_fields = {
            "id": "",
            "method": "",
            "frequency": "",
            "course": "",
            "description": "",
            "original_text": ""
        }
        stage_norm["administration"] = normalize_entity_list(stage_norm.get("administration", []), adm_fields)
        for j, item in enumerate(stage_norm["administration"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_ADM_{j}"

        # responses
        resp_fields = {
            "id": "",
            "name": "",
            "normalized_name": "",
            "response_type": "",
            "state": "",
            "description": "",
            "original_text": ""
        }
        stage_norm["responses"] = normalize_entity_list(stage_norm.get("responses", []), resp_fields)
        for j, item in enumerate(stage_norm["responses"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_RESP_{j}"

        # inheritance
        inh = stage_norm.get("inheritance", {})
        if not isinstance(inh, dict):
            inh = {}
        inh_default = {
            "from_stage": "",
            "symptoms": "none",
            "tongue_signs": "none",
            "pulse_signs": "none",
            "prescription": "none"
        }
        inh_norm = dict(inh_default)
        inh_norm.update(inh)
        stage_norm["inheritance"] = inh_norm

        # changes
        change_fields = {
            "id": "",
            "change_type": "",
            "target_type": "",
            "target_name": "",
            "value": "",
            "from_value": "",
            "to_value": "",
            "description": "",
            "original_text": ""
        }
        stage_norm["changes"] = normalize_entity_list(stage_norm.get("changes", []), change_fields)
        for j, item in enumerate(stage_norm["changes"], start=1):
            if not item["id"]:
                item["id"] = f"{stage_id}_CH_{j}"

        normalized_stages.append(stage_norm)

    normalized = {
        "case_id": case_id,
        "era": era,
        "raw_text": raw_text,
        "case_profile": cp,
        "stages": normalized_stages,
        "graph_nodes": data.get("graph_nodes", []),
        "graph_relations": data.get("graph_relations", [])
    }
    return normalized


def call_deepseek_api(messages: List[Dict], max_retries: int = 3) -> str:
    """调用 DeepSeek API"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_CONFIG["model"],
                messages=messages,
                temperature=MODEL_CONFIG["temperature"],
                top_p=MODEL_CONFIG["top_p"],
                stream=MODEL_CONFIG["stream"],
                max_tokens=384000,
                timeout=REQUEST_TIMEOUT
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
    raise Exception(f"模型调用失败，重试{max_retries}次后仍然失败")


def extract_single_case(case: Dict, case_index: int) -> Tuple[int, Optional[Dict], bool]:
    case_id = case.get("case_id", f"unknown_{case_index}")

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": INSTRUCTION_PROMPT},
            *FEWSHOT_MESSAGES,
            {
                "role": "user",
                "content": f"""
CaseID: {case_id}
Era: {case.get('era', 'unknown')}
Raw medical record:
{case.get('raw_text', '')}
"""
            }
        ]

        response_text = call_deepseek_api(messages)
        print(response_text)
        cleaned = clean_json_response(response_text)
        data = json.loads(cleaned)

        # 强制顶层字段对齐
        if "case_id" not in data:
            data["case_id"] = case_id
        if "era" not in data:
            data["era"] = case.get("era", "")

        if "raw_text" not in data:
            data["raw_text"] = case.get("raw_text", "")

        data = normalize_case_schema(data)

        is_valid, error_msg = validate_json(data, EXTRACTION_SCHEMA)
        if not is_valid:
            logger.warning(f"[VALIDATION ERROR] {case_id}: {error_msg}")
            return case_index, None, False

        logger.info(f"[SUCCESS] {case_id} extracted successfully")
        return case_index, data, True

    except Exception as e:
        logger.error(f"[ERROR] {case_id}: {str(e)}")
        return case_index, None, False


def sort_results_by_id(results: List[Dict], original_cases: List[Dict]) -> List[Dict]:
    id_to_index = {case.get("case_id"): idx for idx, case in enumerate(original_cases)}
    sorted_results = []
    for result in results:
        if result and "case_id" in result:
            cid = result["case_id"]
            if cid in id_to_index:
                sorted_results.append((id_to_index[cid], result))
    sorted_results.sort(key=lambda x: x[0])
    return [result for _, result in sorted_results]


def process_cases_parallel(cases: List[Dict], max_workers: int = MAX_WORKERS) -> Tuple[List[Dict], List[Dict]]:
    results = [None] * len(cases)
    failed_cases = []

    logger.info(f"[PARALLEL] Starting parallel processing of {len(cases)} cases with {max_workers} workers")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(extract_single_case, case, idx): idx
            for idx, case in enumerate(cases)
        }

        completed = 0
        total = len(cases)

        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            case_id = cases[idx].get("case_id", f"unknown_{idx}")

            try:
                case_index, data, success = future.result()
                if success and data:
                    results[case_index] = data
                else:
                    results[case_index] = None
                    failed_cases.append(cases[case_index])
                    logger.warning(f"[FAILED] {case_id} extraction failed")
            except Exception as e:
                logger.error(f"[EXCEPTION] {case_id}: {str(e)}")
                results[idx] = None
                failed_cases.append(cases[idx])

            completed += 1
            if completed % 10 == 0 or completed == total:
                logger.info(f"[PROGRESS] Completed {completed}/{total} cases ({completed / total * 100:.1f}%)")

            if completed % BATCH_SIZE == 0:
                logger.info(f"[BATCH] Completed batch of {BATCH_SIZE} cases, pausing for 3 seconds...")
                time.sleep(3)

    successful_results = [r for r in results if r is not None]
    sorted_results = sort_results_by_id(successful_results, cases)
    return sorted_results, failed_cases


def main():
    all_failed_cases = []

    for file in INPUT_FILES:
        if not os.path.exists(file):
            logger.warning(f"[SKIP] File {file} not found")
            continue

        with open(file, "r", encoding="utf-8") as f:
            cases = json.load(f)

        logger.info(f"[START] Processing {file} with {len(cases)} cases")
        start_time = time.time()

        results, failed_cases = process_cases_parallel(cases)

        elapsed_time = time.time() - start_time
        logger.info(
            f"[TIME] Processing {len(cases)} cases took {elapsed_time:.2f} seconds "
            f"({elapsed_time / max(len(cases), 1):.2f} seconds per case)"
        )

        out = OUTPUT_ANCIENT if "ancient" in file else OUTPUT_MODERN
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"[SAVED] {len(results)} cases to {out}")

        if failed_cases:
            failed_filename = f"failed_{os.path.basename(file)}"
            with open(failed_filename, "w", encoding="utf-8") as f:
                json.dump(failed_cases, f, ensure_ascii=False, indent=2)
            logger.warning(f"[FAILED] {len(failed_cases)} cases saved to {failed_filename}")
            all_failed_cases.extend(failed_cases)

        success_rate = len(results) / max(len(cases), 1) * 100
        logger.info(f"[STATS] Success rate: {success_rate:.1f}% ({len(results)}/{len(cases)})")

        if file != INPUT_FILES[-1]:
            logger.info("[PAUSE] Pausing for 5 seconds before processing next file...")
            time.sleep(5)

    if all_failed_cases:
        with open(FAILED_CASES, "w", encoding="utf-8") as f:
            json.dump(all_failed_cases, f, ensure_ascii=False, indent=2)
        logger.warning(f"[TOTAL FAILED] {len(all_failed_cases)} cases saved to {FAILED_CASES}")

    logger.info("[COMPLETE] Extraction finished")


if __name__ == "__main__":
    main()