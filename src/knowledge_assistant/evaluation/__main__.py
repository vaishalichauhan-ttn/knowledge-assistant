import sys

from knowledge_assistant.evaluation.runner import main as retrieval_main
from knowledge_assistant.evaluation.suite import suite_main

if len(sys.argv) > 1 and sys.argv[1] == "suite":
    raise SystemExit(suite_main(sys.argv[2:]))
raise SystemExit(retrieval_main())