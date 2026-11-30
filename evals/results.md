# ioot eval results

17 test requests. Search: top 10. Ranking: top 5 of 20 hybrid candidates.

## Search: precision@10 (higher is better) and wrong-level rate (lower is better)

| mode | precision@10 | wrong level |
|---|---|---|
| keyword | 72% | 21% |
| semantic | 63% | 27% |
| hybrid | 73% | 22% |

## Ranking: final recommendations

| provider | precision@5 | wrong level | never violations | reasons dropped (unverified) | made-up job ids | avg seconds | errors |
|---|---|---|---|---|---|---|---|
| gemini | 79% | 5% | 0 | 1 of 147 (1%) | 2 | 8.2 | 1 |
| groq | 85% | 8% | 2 | 1 of 87 (1%) | 0 | 8.0 | 9 |

Search candidates containing a 'never' phrase: 8 (the ranker has to filter these out).

## Per request

| request | gemini P@5 | groq P@5 | hybrid P@10 |
|---|---|---|---|
| fresher-python-backend | error | 80% | 70% |
| ai-engineer-llm | 60% | error | 70% |
| entry-data-analyst | 80% | 80% | 70% |
| uiux-designer | 80% | 80% | 80% |
| devops-fresher | 100% | 80% | 90% |
| qa-tester | 100% | 100% | 100% |
| tech-support | 100% | 100% | 100% |
| ml-data-engineer | 80% | 80% | 80% |
| fullstack-react-node | 100% | error | 100% |
| react-frontend-hard | 60% | 80% | 60% |
| dotnet-backend-hard | 80% | error | 40% |
| content-writer-nontech | 80% | error | 90% |
| no-senior-no-night | 100% | error | 80% |
| vague-any-tech | 25% | error | 40% |
| ai-training-parttime | 80% | error | 70% |
| associate-pm-hard | 60% | error | 40% |
| security-entry | 80% | error | 60% |
