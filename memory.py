import json
import os
from collections import defaultdict

class RuleMemory:
    def __init__(self, save_path="rule_memory.json", load_dir=None):
        self.save_path = save_path
        self.rules = defaultdict(list)
        self.load_dir = load_dir

    def add_rule(self, attr_name, rule_dict):
        """
        include:
        "rule": str
        "error_type": str
        "example_value": str(optional)
        """
        if rule_dict not in self.rules[attr_name]:
            self.rules[attr_name].append(rule_dict)

    def get_rule_for_attr(self, attr_name):
        return self.rules.get(attr_name, [])

    def serialize(self):
        return {k:list(v) for k, v in self.rules.items()}

    def save(self):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        with open(self.save_path, 'w', encoding='utf-8') as f:
            json.dump(self.serialize(), f, indent=2, ensure_ascii=False)

    def load(self):
        default_rule = {
            "rule": {},
            "error_type": {}
        }

        directory = os.path.dirname(self.save_path)
        if directory and not os.path.exists(directory):
            try:
                os.makedirs(directory, exist_ok=True)
            except Exception as e:
                print(f"Failed to create directory {directory}: {e}")
        try:
            with open(self.save_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for attr, rules in data.items():
                    self.rules[attr] = rules
        except Exception as e:
            print(f"Unexpected error loading memory from {self.save_path}: {e}")
            return default_rule

    def replace_rules(self, attr_name, accepted_rules):
        if not accepted_rules:
            print(f"EMPTY accept rule in {attr_name}!")
            return
        self.rules[attr_name] = []
        for rule in accepted_rules:
            self.add_rule(attr_name, rule)




