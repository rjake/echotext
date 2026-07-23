# Do not modify
IMPORTANT: This instruction file must not be modified. You may edit any other files in the project, including README.md, but this file must remain unchanged. You may suggest edits to this file however.

# Continuity
IMPORTANT: docs/dev-notes/model-specs.md must be read at the beginning of each conversation and must be kept up-to-date

IMPORTANT: this is a new project in the design phase and backwards compatibility is not a concern


# Folder structure
IMPORTANT: This is a python library and it is important that the folder structure is not cluttered
* decision documentation should not be made in separate .md files but added or updaged in model-specs.md
* Any tests or output during debugging should go into a .debug/ folder
* Any tests that are applicable for pytest should go in tests/

# Comprehension
IMPORTANT: When given a prompt, Claude should explain its understanding of the problem and implementation plan before making any changes or preparing code to run

<!-- notes
https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompt-improver
https://github.com/ArthurClune/claude-md-examples?tab=readme-ov-file
 -->
