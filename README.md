RAG RESUME MATCHING AGENT



This project is an AI-based resume matching system.



It helps recruiters find the best candidates for a job.



The project uses:



Python

LangGraph

RAG

ChromaDB

Streamlit





WHAT DOES THE PROJECT DO?



The user gives a job requirement.



Example:



Find Python developers with 3+ years experience and Django.



The agent then:



1\. Reads the job requirement.

2\. Finds the required skills and experience.

3\. Searches the resumes.

4\. Ranks the candidates.

5\. Gives a match score.

6\. Shows candidate strengths and gaps.

7\. Compares candidates.

8\. Explains why one candidate ranked higher.

9\. Allows the user to add new requirements.

10\. Generates interview questions.

11\. Gives a final hire or no-hire recommendation.





MAIN WORKFLOW



START

&#x20; |

&#x20; v

Parse Job Description

&#x20; |

&#x20; v

Extract Requirements

&#x20; |

&#x20; v

Search Resumes

&#x20; |

&#x20; v

Rank Candidates

&#x20; |

&#x20; v

Generate Report

&#x20; |

&#x20; v

Human Feedback

&#x20; |

&#x20; v

END





PROJECT FILES



app.py

Streamlit user interface.



matching\_agent.py

Main LangGraph agent.



resume\_rag.py

Reads and processes resume files.



job\_matcher.py

Candidate matching and ranking.



fs\_tools.py

File system tools.



test\_agent.py

Tests for the project.



requirements.txt

Required Python packages.



README.md

Project information.



resumes

Contains the resume PDF files.



data

Contains ChromaDB data.





RAG



The project uses RAG to search resume information.



The resume PDFs are processed and information is extracted.



The extracted information includes:



Candidate name

Skills

Experience

Education

Professional summary

Technical skills

Key experience



The information is stored in ChromaDB and used during candidate matching.





EXAMPLE QUERIES



Search candidates:



Find me Python developers with 3+ years experience and Django



Compare candidates:



Compare the top 3 candidates



Explain ranking:



Why did Rahul Kumar rank higher than Arjun Mehta?



Add a requirement:



Now require React



Generate interview questions:



Interview questions for Rahul Kumar



Run screening:



Run final screening



Final recommendation:



Final recommendation





CANDIDATE MATCHING



Example result:



1\. Rahul Kumar - 82.56% - QUALIFIED

2\. Arjun Mehta - 78.02% - PARTIAL

3\. Sneha Reddy - 52.83% - BORDERLINE

4\. Priya Sharma - 37.85% - BORDERLINE

5\. Vikram Rao - 37.62% - BORDERLINE



The system also shows the strengths and gaps of each candidate.





CANDIDATE COMPARISON



The user can compare candidates.



Example:



Compare the top 3 candidates



The system shows:



Match score

Experience

Matched skills

Missing skills

Preferred skills

Qualification status





RANKING EXPLANATION



The user can ask:



Why did Rahul Kumar rank higher than Arjun Mehta?



The system explains the difference using:



Experience

Skills

Semantic match

Overall score





REQUIREMENT REFINEMENT



The user can change the requirements during the conversation.



First:



Find me Python developers with 3+ years experience and Django



Then:



Now require React



The agent updates the requirements and ranks the candidates again.





INTERVIEW QUESTIONS



The system can generate interview questions for a candidate.



Example:



Interview questions for Rahul Kumar



The questions are based on the candidate's matched and missing skills.





MULTI-ROUND SCREENING



The project supports multiple screening rounds.



The system first checks the candidates.



Then it performs deeper screening.



Finally, it gives a recommendation.



Possible recommendations:



HIRE

BORDERLINE

NO-HIRE



Example:



Rahul Kumar - HIRE

Arjun Mehta - BORDERLINE

Sneha Reddy - NO-HIRE

Priya Sharma - NO-HIRE

Vikram Rao - NO-HIRE





HOW TO RUN



Step 1: Activate the virtual environment.



Windows:



venv\\Scripts\\activate



Step 2: Install packages.



pip install -r requirements.txt



Step 3: Process the resumes.



python resume\_rag.py



Step 4: Start the application.



streamlit run app.py



Step 5: Open the application in a browser.



http://localhost:8501





SAMPLE RESUMES



The project currently contains five sample resumes:



Arjun Mehta

Priya Sharma

Rahul Kumar

Sneha Reddy

Vikram Rao





ASSIGNMENT REQUIREMENTS



PART A - AGENT ARCHITECTURE



The project includes:



LangGraph agent

Agent state

Conversation history

Job requirements

Candidate rankings

Resume search

Report generation

Human feedback





PART B - INTERACTIVE FEATURES



The project includes:



Natural language queries

Candidate comparison

Requirement refinement

Ranking explanation





PART C - ADVANCED FEATURES



The project includes:



Multi-round screening

Interview questions

Candidate strengths and gaps

Final hire/no-hire recommendation





CONCLUSION



This project is an AI resume matching assistant.



It helps recruiters find suitable candidates faster and understand why candidates match a job.

