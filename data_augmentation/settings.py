SOURCE_ORDER_SALT = bytes.fromhex("763137736f757263657631377372635f")

SETTINGS = {
    "seed": 42,
    "source_selection": {
        "minimum_words": 3,
        "maximum_words": 120,
        "pair_budget": 16384,
        "quota_power": 0.7,
        "candidate_partners": 128,
        "svd_dimensions": 128,
        "max_source_rows_per_student": 40,
    },
    "generation": {
        "per_pair": 2,
        "temperature": 0.85,
        "top_p": 0.95,
        "top_k": 50,
        "max_new_tokens": 384,
        "max_input_tokens": 4096,
    },
    "selection": {"minimum_accepted": 2048, "maximum_accepted": 8192},
    "models": {
        "generator": {
            "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
            "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        }
    },
    "split_sha256": {"train": "12be472a63f1418a1c1e155157f12bffc9c4849741d4a85d2b6bc873dc0bcd60"},
    "rows": {"train": 19138},
}

CODING_DEFINITIONS = {
    "cognitive_scaffolding": [
        [
            "confirmatory feedback",
            "Giving confirmay feedback on the answer (saying the answer is " "correct)",
        ],
        [
            "negative feedback",
            "Giving negative feedback on the answer (saying the answer is " "wrong)",
        ],
        ["correcting", "Correcting errors in students' problem solving process"],
        [
            "giving instruction",
            "Decomposing a complex task into simpler ones, do part of the "
            "task, initiate a task and let the student do the rest",
        ],
        [
            "giving explanation",
            "Explaining the related concepts and principles, providing " "additional information. ",
        ],
        [
            "providing futher references",
            "Providing information sources related to the topic for " "references",
        ],
        ["questioning", "Asking questions that provoke thoughts and constructive " "scaffolding\n"],
        [
            "asking for elaboration",
            "Asking the student to provide an elaboration on their thoughts " "or solutions",
        ],
    ],
    "affective_support": [
        [
            "praising and encouraging ",
            "Giving praise for tutees' success and encourage them to keep their " "work",
        ],
        ["managing frustration", "Taking care of students' negative feelings"],
    ],
    "metacognitive_support": [
        [
            "managing discussions",
            "Managing the logistics of discussion and adjusting questions " "and answers,",
        ]
    ],
    "direct_guidance": [["giving answers ", "Directly giving answers to the question"]],
    "regarding_tutoring": [
        ["encouraging peer tutoring", "Encouraging (other) students' peer tutoring interactions"],
        [
            "guiding peer tutoring ",
            "Giving feedback on (other) students' peer tutoring interactions",
        ],
        ["acknoweldging tutor issue", "Showing uncertainty as a tutor"],
    ],
}
