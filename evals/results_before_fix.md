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
| gemini | 78% | 5% | 0 | 0 of 156 (0%) | 1 | 5.6 | 1 |
| groq | 87% | 7% | 2 | 5 of 35 (14%) | 0 | 18.8 | 14 |

Search candidates containing a 'never' phrase: 8 (the ranker has to filter these out).

## Per request

| request | gemini P@5 | groq P@5 | hybrid P@10 |
|---|---|---|---|
| fresher-python-backend | 60% | 80% | 70% |
| ai-engineer-llm | 60% | 80% | 70% |
| entry-data-analyst | 80% | error | 70% |
| uiux-designer | 80% | error | 80% |
| devops-fresher | 100% | error | 90% |
| qa-tester | 100% | error | 100% |
| tech-support | 100% | 100% | 100% |
| ml-data-engineer | error | error | 80% |
| fullstack-react-node | 100% | error | 100% |
| react-frontend-hard | 60% | error | 60% |
| dotnet-backend-hard | 100% | error | 40% |
| content-writer-nontech | 80% | error | 90% |
| no-senior-no-night | 100% | error | 80% |
| vague-any-tech | 25% | error | 40% |
| ai-training-parttime | 60% | error | 70% |
| associate-pm-hard | 60% | error | 40% |
| security-entry | 80% | error | 60% |
