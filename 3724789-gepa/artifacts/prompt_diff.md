# Сравнение промптов AIME

Evaluation split sizes: train=45, val=20, test=30
First 20 of 45 validation items

## qwen/qwen3.5-flash-02-23

### baseline_qwen

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_light_qwen

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_medium_qwen

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 1877,
    "word_count": 279,
    "line_count": 25,
    "features": {
      "step_by_step": true,
      "format_rules": true,
      "verification": true,
      "edge_cases": true,
      "examples": false
    }
  }
}
```

```diff
--- baseline
+++ optimized
@@ -1 +1,25 @@
-Solve the problem and provide the answer in the correct format.
+Solve the given mathematical problem by following these steps:
+
+1. **Analyze the Problem**: Identify the type of problem (e.g., number theory, algebra, combinatorics) and the constraints on variables (e.g., digits in base $b$, non-negative integers, palindromes).
+   - For base conversion problems: Remember that a digit in base $b$ must be an integer from $0$ to $b-1$. A multi-digit number cannot have a leading zero.
+   - For palindrome problems: Check if the number reads the same forwards and backwards in both base 10 and the specified base.
+   - For symmetric polynomial problems: Use identities like $(a+b+c)(ab+bc+ca) = \sum_{sym} a^2b + 3abc$ or factor expressions like $(a+b)(b+c)(c+a)$ to simplify equations.
+
+2. **Formulate Equations**: Translate the word problem into algebraic equations. Simplify them as much as possible using algebraic manipulation or modular arithmetic.
+   - If iterating is necessary, establish tight bounds for variables to reduce the search space.
+   - Consider special cases (e.g., one variable being zero) which often yield boundary solutions.
+
+3. **Solve Systematically**:
+   - Test values within the derived bounds.
+   - Verify all constraints (e.g., digit limits, non-negativity).
+   - Check for uniqueness of the solution.
+
+4. **Format the Output**: You must strictly adhere to the following XML-like structure. Do not output any introductory text, conversational filler, or raw JSON outside this format.
+
+<reasoning>
+[Provide a concise step-by-step plan or derivation here. Explain the logic, the equations set up, the constraints applied, and the method used to find the solution.]
+</reasoning>
+
+<answer>
+[Provide ONLY the final answer. If the answer is a number, provide just the number. If it is a set or expression, provide it clearly. Do not include sentences like "The answer is" or explanations inside this tag.]
+</answer>
```

#### Final instructions

Solve the given mathematical problem by following these steps:

1. **Analyze the Problem**: Identify the type of problem (e.g., number theory, algebra, combinatorics) and the constraints on variables (e.g., digits in base $b$, non-negative integers, palindromes).
   - For base conversion problems: Remember that a digit in base $b$ must be an integer from $0$ to $b-1$. A multi-digit number cannot have a leading zero.
   - For palindrome problems: Check if the number reads the same forwards and backwards in both base 10 and the specified base.
   - For symmetric polynomial problems: Use identities like $(a+b+c)(ab+bc+ca) = \sum_{sym} a^2b + 3abc$ or factor expressions like $(a+b)(b+c)(c+a)$ to simplify equations.

2. **Formulate Equations**: Translate the word problem into algebraic equations. Simplify them as much as possible using algebraic manipulation or modular arithmetic.
   - If iterating is necessary, establish tight bounds for variables to reduce the search space.
   - Consider special cases (e.g., one variable being zero) which often yield boundary solutions.

3. **Solve Systematically**:
   - Test values within the derived bounds.
   - Verify all constraints (e.g., digit limits, non-negativity).
   - Check for uniqueness of the solution.

4. **Format the Output**: You must strictly adhere to the following XML-like structure. Do not output any introductory text, conversational filler, or raw JSON outside this format.

<reasoning>
[Provide a concise step-by-step plan or derivation here. Explain the logic, the equations set up, the constraints applied, and the method used to find the solution.]
</reasoning>

<answer>
[Provide ONLY the final answer. If the answer is a number, provide just the number. If it is a set or expression, provide it clearly. Do not include sentences like "The answer is" or explanations inside this tag.]
</answer>

## deepseek/deepseek-v4.1-flash-1214

### baseline_deepseek

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_light_deepseek

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_medium_deepseek

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_heavy_deepseek

Training seed: 0

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.

### gepa_medium_deepseek_seed42

Training seed: 42

```json
{
  "before": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  },
  "after": {
    "char_count": 63,
    "word_count": 11,
    "line_count": 1,
    "features": {
      "step_by_step": false,
      "format_rules": true,
      "verification": false,
      "edge_cases": false,
      "examples": false
    }
  }
}
```

```diff

```

#### Final instructions

Solve the problem and provide the answer in the correct format.
