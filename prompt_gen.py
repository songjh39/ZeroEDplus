
import re
import json
import random

# def kb_gen_prompt(attr_name, dataset_name, idx_list, dirty_csv, attr_analy_content):

# 指南生成的（2）：提供所有常见错误类型的描述，将抽象错误类别与领域特定上下文结合，利用 LLM 的推理能力，为 ED 提供具体示例、原因与检测方法。
# 基于上述错误类型生成一些可能的错误示例
def guide_gen_prompt(attr_name, dataset_name, idx_list, dirty_csv, attr_analy_content):
    prompt = f'You are a top data scientist, especially in data cleaning. Please generate a comprehensive and expert guide for identifying and analyzing common errors in the \'{attr_name}\' attribute of the \'{dataset_name}\' table:'
    if len(attr_analy_content) > 0:
        prompt += f"\n\nHere are the data distribution analysis results for the attribute \'{attr_name}\':"
        prompt += attr_analy_content
    prompt += f'\n\nHere are some examples for \'{attr_name}\' along with strong correlated attribute values:\n'
    
    max_example_num = 20
    idx_list = idx_list[:max_example_num] if len(idx_list) > max_example_num else idx_list
    random.shuffle(idx_list)
    example_vals = []
    for idx in idx_list:
        example_vals.append(str(dirty_csv.loc[int(idx), :].to_dict()))
    example_vals_str = '\n'.join(example_vals)
    prompt += example_vals_str
    
    prompt += f'\n\nPlease first explain the meaning of attribute \'{attr_name}\'.\n'
    prompt += f'\n\nThen, for each error type below, considering the data distribution analysis results, provide specific causes, examples, and detection methods for \'{attr_name}\':\n'
    prompt += '1. Pattern Violations: Expected formats and non-conforming value identification.\n'
    prompt += '2. Missing Values: Explicit null indicators and implicit missing data patterns.\n'
    prompt += f'3. Constraint Violations: Relationships of \'{attr_name}\' with other attributes and how to verify them.\n'
    prompt += '4. Out-of-domain Values: Valid value range/set and possible outliers.\n'
    prompt += '5. Typos: Common misspellings or data entry errors and detection strategies.\n'
    prompt += '6. Common Knowledge Violations: Expected rules/facts and methods to identify contradictions.\n\n'
    prompt += f'Please also generate some possible errors for the \'{attr_name}\' attribute data based on the above error types. '
    prompt += '\n\nIMPORTANT NOTE: When analyzing potential errors, if you are not completely certain that a value is wrong, please respect the mainstream data distribution patterns. Some values that appear unusual may actually be valid according to local requirements or domain-specific conventions. Only flag values as errors when you have high confidence they violate clear patterns or rules.'
    return prompt

# LLM标注的第二步，利用上面生成的指南标注数据
def error_check_prompt(col_values, col_name):
    lines = col_values.strip().split('\n')
    try:
        col_list = re.findall(r'"([^"]+)"\s*:', lines[0])
    except json.JSONDecodeError as e:
       print(f"JSON Decode Error: {e}")
       print(f"Problematic JSON string: {lines[0]}")

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}
    
    prompt = ""
    prompt += f"As a data quality expert, please first analyze attribute relations and analyze the '{col_name}' attribute values for potential errors. Ignore case sensitivity\n"
    prompt += f"Provide your analysis on `{col_name}` values in JSON format as follows, **do not care problems in other attributes**:\n\n"
    prompt += '''
```json
{'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
  "entries": [
    {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    },
    {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    }
  ]
}
```
\n\n'''
    prompt += "If unsure, do not indicate an error.\n"
    prompt += "- Please ignore the case sensitivity issues.\n\n"
    prompt += "-----------------------------------------------\n\n"
    prompt += "Here are the given inputs:\n"
    prompt += f"Values of column '{col_name}' along with related attribute values:\n"
    prompt += f"'{col_values}'\n"
    prompt += f"Provide your analysis on `{col_name}` values in the required JSON format, **do not care problems in other attributes**:\n"
    return prompt


def error_check_prompt_fixed(col_values, col_name):
    lines = col_values.strip().split('\n')
    try:
        col_list = re.findall(r'"([^"]+)"\s*:', lines[0])
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        print(f"Problematic JSON string: {lines[0]}")

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}

    prompt = ""
    prompt += f"As a data quality expert, please first analyze attribute relations and analyze the '{col_name}' attribute values for potential errors. Ignore case sensitivity\n"
    prompt += f"Provide your analysis on `{col_name}` values in JSON format as follows, **do not care problems in other attributes**:\n\n"
    prompt += '''
    ```json
    {'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
      "entries": [
        {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
        },
        {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    }
  ]
}
```'''

    prompt += "\n\n"
    prompt += "❗ Critical Instructions:\n"
    prompt += "- **Never guess**. If no definitive error is present, set `has_error_in_...` to `false`.\n"
    prompt += "- **Case sensitivity is irrelevant** — treat 'ABC' and 'abc' as identical.\n"
    prompt += "- **Do not infer errors from missing context** (e.g., a hospital name without a city is not necessarily wrong).\n\n"

    prompt += "-----------------------------------------------\n\n"
    prompt += "Here are the given inputs:\n"
    prompt += f"Values of column '{col_name}' along with related attribute values:\n"
    prompt += f"'{col_values}'\n"
    prompt += f"Provide your analysis on `{col_name}` values in the required JSON format. **Be conservative. When in doubt, mark as NO ERROR.**\n"

    return prompt


def error_checking_prompt_with_rules(col_values, col_name, historical_rules=None):
    lines = col_values.strip().split('\n')
    try:
        col_list = re.findall(r'"([^"]+)"\s*:', lines[0])
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        print(f"Problematic JSON string: {lines[0]}")

    if col_name not in col_list:
        col_list.insert(0, col_name)

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}

    prompt = ""
    prompt += f"As a data quality expert,  Analyze the following rows and focus ONLY on the `{col_name}` attribute.\n"
    if historical_rules and len(historical_rules) > 0:
        prompt += "previously identified cleaning rules for this attribute:\n"
        for i, rule in enumerate(historical_rules, 1):
            prompt += f"{i}. [error_type: {rule.get('error_type', 'Unknown')}] {rule.get('rule', 'No rule provided')}\n"
        prompt += "\n Use these rules to guide your analysis, but feel free to propose new ones if needed.\n\n"

    prompt += (
        f"Your task:\n"
        f"1. Analysis attribute relationships involving '{col_name}'.\n"
        f"2. For each row, determine if the '{col_name}' value is erroneous.\n "
        f"3. If erroneous, provide:\n"
        f"   -A brief error reason\n"
        f"   -The most relevant error type (choose from: Pattern Violations, Missing Values, Constraint Violations, Out-of domain Values, Typos, Common Knowledge Violations)\n"
        f"4. At the end, summerize **generalizable cleaning rules** derived from all erroneous cases you identified, along with their error types.\n\n"
    )
    prompt += '''Output format (strict JSON):\n
    ```json
    {'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
      "entries": [
        {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += f'''\n"error_type":"[The most relevant error type]", '''
    prompt += '''
        },
        {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += f'''\n"error_type":"[The most relevant error type]", '''
    prompt += '''
        }
      ] '''
    prompt += '  "general_cleaning_rules": [\n'
    prompt += '    {\n'
    prompt += '      "rule": "Date must follow YYYY-MM-DD format",\n'
    prompt += '      "error_type": "[The most relevant error type]"\n'
    prompt += '    }\n'
    prompt += '  ]\n}\n```\n\n'

    prompt += "- Only flag errors with high confidence.\n"
    prompt += "- Ignore case sensitivity.\n"
    prompt += "- Do NOT comment on other attributes.\n\n"
    prompt += "-----------------------------------------------\n\n"
    prompt += f"Input data:\n{col_values}\n\n"
    prompt += "Now provide your analysis in the required JSON format:\n"
    return prompt



# 错误增强
def create_err_gen_inst_prompt(clean_vals, dirty_vals, target_attribute, num_errors=20):
    if len(clean_vals) > 0:
        temp_vals = clean_vals[0]
    elif len(dirty_vals) > 0:
        temp_vals = dirty_vals[0]
    else:
        print(f"No vals in clean_vals and dirty_vals of attr {target_attribute}")
        temp_vals = f"{target_attribute}: none"
    attrs = re.findall(r"'(\w+)':", str(temp_vals))
    template_dict_1 = {key: f'{key}_val_1' for key in attrs}
    template_dict_1[target_attribute] = 'error_value_1'
    template_dict_2 = {key: f'{key}_val_2' for key in attrs}
    template_dict_2[target_attribute] = 'error_value_2'
    
    prompt = f"""
You are a data quality analyst with extensive experience in identifying and generating realistic data errors. Your task is to analyze a given dataset and generate plausible errors for a specific attribute, simulating real-world data quality issues.

I will provide you with a sample of **possible** clean and dirty values in a tabular format for various attributes. Your objectives are to:

1. Analyze the data to identify patterns, relationships, and constraints between attributes.
2. Focus on the attribute named `{target_attribute}` and generate realistic errors that could occur in real-world scenarios.
3. Ensure the errors you generate are diverse and cover multiple error types.

Your task is to analyze the data and identify inner relationships. Based on this analysis, generate errors specifically for the attribute `attribute_name` as they might occur in real-world scenarios. 
The types of errors include the following ones
1. Pattern Violations: Values that don't match the expected format
2. Explicit/Implicit Missing Values: Null values or placeholders for missing data
3. Constraints Violations: Values that conflict with other columns or violate business rules
4. Out-of-domain values: Values outside the expected range or set
5. Typos: Spelling or data entry errors
6. Violate common knowledge: Values that contradict widely known facts
"""
    prompt += f"For the attribute `{target_attribute}`, here are the given **possible** clean tuples:\n"
    prompt += '\n'.join([str(i) for i in clean_vals]) + '\n'
    prompt += f"There are also some **possible** wrong tuples for reference:\n"
    prompt += '\n'.join([str(i) for i in dirty_vals]) + '\n\n'
    prompt += f"Please analyze the error pattern and generate {num_errors} realistic errors specifically for the attribute `{target_attribute}`:\n"
    prompt += f"""
The output should be in the following strict format:
['{target_attribute}', error_value_1, Reason: 'Error type1: Specific reason', {str(template_dict_1)}]
['{target_attribute}', error_value_2, Reason: 'Error type2: Specific reason', {str(template_dict_2)}]
...
Please ensure that the reasons for each error are clearly specified.
Do not be the same as the reference values.
--------------------------------------------------------------------------
"""
    return prompt

# 错误原因感知，生成可执行代码形式的错误检查规则，
# 在未区分错误和正确数据的情况下让LLM生成错误检测函数，不要求提供错误原因
def pre_func_prompt(attr_name, data_example):
    prompt = (
        f"You are a Data Cleaning Specialist tasked with distinguishing between clean and dirty cells in the `{attr_name}`.\n\n"
        
        f"Here are examples for the '{attr_name}' column:\n"
        f"{data_example}\n\n"

        "Your task:\n"
        f"1. Analyze the `{attr_name}` column values.\n"
        "2. Create precise judge functions in Python that:\n"
        f"- Receive the row content of the `{attr_name}` column\n"
        "- Return True for clean values, False for dirty values\n"
        "- Use the naming convention 'is_clean_[judgment]'\n"
        "- Cover different perspectives of cleanliness as possible\n"
        "- Do not contain blank lines inner functions\n\n"

"Example function code snippet:\n"
"```python "
f"def is_clean_[judgment](row, attr):\n"
f"    # Value of `{attr_name}` is row[attr]\n"
"    # Your logic here\n"
"    return True  # or False\n"
"```\n"
"Provide your functions below:\n"
    )
    return prompt

#在区分错误和正确数据的情况下让LLM生成错误检测函数，要求提供错误原因

def err_clean_func_prompt(attr_name, clean_info, errs_info):
    prompt = (
        f"You are a Data Cleaning Specialist tasked with identifying and distinguishing between clean and dirty cells in the `{attr_name}` column.\n\n"
        f"Clean examples for the '{attr_name}' column:\n"
        f"{clean_info}\n\n"
        f"Error examples for the '{attr_name}' column:\n"
        f"{errs_info}\n\n"

        "Your task:\n"
        f"1. Analyze the `{attr_name}` column values.\n"
        "2. Compare the differences between clean and dirty values.\n"
        "3. Create precise judge functions in Python that:\n"
        f"- Receive the row content of the `{attr_name}` column\n"
        "- Return True for clean values, False for dirty values\n"
        "- Use the naming convention 'is_clean_[judgment]'\n"
        "- Cover different perspectives of cleanliness as possible\n"
        "- Do not contain blank lines inner functions\n\n"

"Example function code snippet:\n"
"```python "
f"def is_clean_[judgment](row, attr):\n"
f"    # Value of `{attr_name}` is row[attr]\n"
"    # Your logic here\n"
"    return True  # or False\n"
"```\n"
"Provide your functions below:\n"
    )
    return prompt

def err_clean_func_prompt_change(attr_name, clean_info, errs_info):
    prompt = (
        f"You are a Data Cleaning Specialist tasked with identifying and distinguishing between clean and dirty cells in the `{attr_name}` column.\n\n"
        f"Clean examples for the '{attr_name}' column:\n"
        f"{clean_info}\n\n"
        f"Error examples for the '{attr_name}' column:\n"
        f"{errs_info}\n\n"

        "Your task:\n"
        f"1. Analyze the `{attr_name}` column values.\n"
        "2. Compare the differences between clean and dirty values.\n"
        "3. Create precise judge functions in Python that:\n"
        f"- Receive the row content of the `{attr_name}` column\n"
        "- Return True for clean values, False for dirty values\n"
        "- Use the naming convention 'is_clean_[judgment]'\n"
        "- Cover different perspectives of cleanliness as possible\n"
        "- Do not contain blank lines inner functions\n\n"

"Example function code snippet:\n"
"```python "
f"def is_clean_[judgment](row, attr):\n"
f"    # Value of `{attr_name}` is row[attr]\n"
"    # Your logic here\n"
"    return True  # or False\n"
"```\n"
"Provide your functions below:\n"
    )
    return prompt





def analyze_conflict_prompt(attr, conflict_records, related_attrs_dict, clean_records = None,  max_samples = 20):
    if not conflict_records:
        return []
    related_attrs = list(related_attrs_dict.get(attr, []))
    conflict_values = []
    for rec in conflict_records:
        if rec["attribute"] != attr:
            continue
        full_row = rec["value"]
        filtered_row = {k: v for k, v in full_row.items() if k in [attr] + related_attrs}
        conflict_values.append(filtered_row)

    if not conflict_values:
        return ""
    sampled_values = conflict_values[:max_samples]
    conflict_str = "\n".join([str(v) for v in sampled_values])

    clean_str = ""
    if clean_records:
        filtered_clean = []
        for row in clean_records:
            filtered_row = {k: v for k, v in row["value"].items() if k in [attr] + related_attrs}
            filtered_clean.append(filtered_row)

            # 限制数量，避免 prompt 过长
        sampled_clean = filtered_clean[:max_samples]
        clean_str = "\n".join([str(v) for v in sampled_clean])

    prompt = f"""
As a senior data quality expert. Below are two sets of real data rows concerning the attribute '{attr}':

1. **CONFIRMED DIRTY SAMPLES**: These values were initially labeled as CLEAN but were consistently flagged as ERRONEOUS by multiple validation functions.
2. **CONFIRMED CLEAN SAMPLES**: These values have passed all validation checks and are verified to be CORRECT.

YOUR task:
1. Group the rows by their underlying error causes.
2. For each distinct error pattern, determine its MOST LIKELY error type from these six categories:
   - Pattern Violations
   - Missing Values
   - Constraint Violations
   - Out-of-domain Values
   - Typos
   - Common Knowledge Violations

3. For each group, synthesize a GENERALIZED TRIGGER PATTERN that explains WHY such values are erroneous.
    - This pattern should be abstract enough to apply to future unseen data.
    - Example: "Value contains non-numeric characters in a numeric-only field" or "Date is in MM/DD/YYYY format but system expects YYYY-MM-DD".
    
4. Finally, picked ONE representative example from the input that best illustrates this patterns.


Output STRICTLY in JSON format:
```json
[
{{
  "error_type": "Pattern Violations",
  "trigger_pattern": "The value uses comma as decimal separator instead of dot.",
  "example": {{"{attr}": "3,14", "other_attr": "X"}}
}},
{{
    "error_type": "Out-of-domain Values",
    "trigger_pattern": "Phone number has fewer than 7 digits after removing separators.",
    "example": {{"{attr}": "123", "country": "US"}}
  }}
]
--- CONFIRMED DIRTY SAMPLES (focus on '{attr}') ---
{conflict_str}
--- CONFIRMED CLEAN SAMPLES (for contrast) ---
{clean_str if clean_str else "(No clean samples provided)"}

Provide your analysis on `{attr}` values in the required JSON format, **do not care problems in other attributes
"""
    return prompt



def error_checking_prompt_with_rules_change(col_values, col_name, historical_rules=None):
    lines = col_values.strip().split('\n')
    try:
        col_list = re.findall(r'"([^"]+)"\s*:', lines[0])
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        print(f"Problematic JSON string: {lines[0]}")

    if col_name not in col_list:
        col_list.insert(0, col_name)

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}

    prompt = ""
    prompt += f"As a data quality expert,  Analyze the following rows and focus ONLY on the `{col_name}` attribute.\n"
    if historical_rules and len(historical_rules) > 0:
        prompt += "previously identified cleaning rules for this attribute:\n"
        for i, rule in enumerate(historical_rules, 1):
            prompt += f"{i}. [error_type: {rule.get('error_type', 'Unknown')}] {rule.get('rule', 'No rule provided')}\n"
        prompt += "\n Use these rules to guide your analysis, but feel free to propose new ones if needed.\n\n"

    prompt += (
        f"Your task:\n"
        f"1. Analysis attribute relationships involving '{col_name}'.\n"
        f"2. For each row, analyze the '{col_name}' attribute values for potential errors.\n "
        f"3. If erroneous, provide:\n"
        f"   -A brief error reason\n"
        f"   -The most relevant error type (choose from: Pattern Violations, Missing Values, Constraint Violations, Out-of domain Values, Typos, Common Knowledge Violations)\n"
        f"4. At the end, summerize **generalizable cleaning rules** derived from all erroneous cases you identified, along with their error types.\n\n"
    )
    prompt += '''Output format (strict JSON):\n
    ```json
    {'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
      "entries": [
        {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += f'''\n"error_type":"[The most relevant error type]", '''
    prompt += '''
        },
        {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += f'''\n"error_type":"[The most relevant error type]", '''
    prompt += '''
        }
      ] '''
    prompt += '  "general_cleaning_rules": [\n'
    prompt += '    {\n'
    prompt += '      "rule": "Date must follow YYYY-MM-DD format",\n'
    prompt += '      "error_type": "[The most relevant error type]"\n'
    prompt += '    }\n'
    prompt += '  ]\n}\n```\n\n'

    prompt += "- If unsure, do not indicate an error.\n"
    prompt += "- Please ignore the case sensitivity issues.\n"
    prompt += "- DO NOT care problems in other attributes.\n\n"
    prompt += "-----------------------------------------------\n\n"
    prompt += f"Input data:\n{col_values}\n\n"
    prompt += "Now provide your analysis in the required JSON format:\n"
    return prompt


def error_check_prompt_rule_mixed(col_values, col_name, historical_rules=None):
    lines = col_values.strip().split('\n')
    try:
        col_list = re.findall(r'"([^"]+)"\s*:', lines[0])
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        print(f"Problematic JSON string: {lines[0]}")

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}

    prompt = ""
    prompt += f"As a data quality expert, please first analyze attribute relations and analyze the '{col_name}' attribute values for potential errors. Ignore case sensitivity\n"

    if historical_rules and len(historical_rules) > 0:
        prompt += "Previously identified cleaning rules for this attribute are provided below. These rules only capture a subset of error patterns observed in some erroneous records and are not exhaustive:\n"
        for i, rule in enumerate(historical_rules, 1):
            prompt += f"{i}. [error_type: {rule.get('error_type', 'Unknown')}] {rule.get('rule', 'No rule provided')}\n"
        prompt += "\n These rules are for reference only and may not cover all possible error cases. Use them as guidance for your analysis, but do not rely on them exclusively. You are encouraged to identify additional error patterns and propose new rules if necessary.\n\n"

    prompt += f"Provide your analysis on `{col_name}` values in JSON format as follows, **do not care problems in other attributes**:\n\n"
    prompt += '''
```json
{'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
  "entries": [
    {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    },
    {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    }
  ]
}
```
\n\n'''
    prompt += "If unsure, do not indicate an error.\n"
    prompt += "- Please ignore the case sensitivity issues.\n\n"

    # NOTE 20260429 LLM输出属性格式问题修复尝试
    prompt += (
        "IMPORTANT REMINDER:\n"
        "- 'value_row' must be copied EXACTLY from input.\n"
        "- DO NOT normalize, reformat, or rename anything.\n"
        "- Especially DO NOT change keys like 'beer_name'.\n\n"
    )

    prompt += "-----------------------------------------------\n\n"
    prompt += "Here are the given inputs:\n"
    prompt += f"Values of column '{col_name}' along with related attribute values:\n"
    prompt += f"'{col_values}'\n"
    prompt += f"Provide your analysis on `{col_name}` values in the required JSON format, **do not care problems in other attributes**:\n"
    return prompt
