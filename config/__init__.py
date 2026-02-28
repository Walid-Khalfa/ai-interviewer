"""Configuration module for AI Interviewer."""

# Role-specific interview questions
QUESTION_BANKS = {
    "Backend": [
        "Explain the difference between REST and GraphQL APIs. When would you choose one over the other?",
        "What is database indexing and how does it improve query performance?",
        "Describe the concept of microservices architecture. What are its pros and cons?",
        "How do you handle authentication and authorization in web applications?",
        "Explain the concept of caching. What caching strategies have you used?",
        "What is SQL injection and how do you prevent it?",
        "Describe the ACID properties of databases.",
        "How would you design a scalable API rate limiting system?",
    ],
    "Frontend": [
        "Explain the difference between React component lifecycle and React Hooks.",
        "What is the Virtual DOM and how does it improve performance?",
        "Describe the concept of state management. What solutions have you used?",
        "How do you optimize a web application for performance?",
        "What is CSS-in-JS and when would you use it?",
        "Explain the difference between CSS Grid and Flexbox.",
        "How do you ensure web accessibility in your applications?",
        "What is SSR (Server-Side Rendering) and CSR (Client-Side Rendering)?",
    ],
    "Data Scientist": [
        "Explain the difference between supervised and unsupervised learning.",
        "What is overfitting and how do you prevent it?",
        "Describe the bias-variance tradeoff.",
        "What metrics would you use to evaluate a classification model?",
        "Explain what cross-validation is and why it's important.",
        "What is feature engineering and why does it matter?",
        "Describe the difference between bagging and boosting.",
        "How do you handle missing data in a dataset?",
    ],
    "DevOps": [
        "Explain the concept of CI/CD. What tools have you used?",
        "What is Docker and how does it differ from virtual machines?",
        "Describe Kubernetes architecture and its main components.",
        "How do you monitor applications in production?",
        "What is Infrastructure as Code? What tools have you used?",
        "Explain the difference between horizontal and vertical scaling.",
        "How do you handle secrets management in your infrastructure?",
        "What is a load balancer and how does it work?",
    ],
    "Full Stack": [
        "Explain the full request-response cycle in a web application.",
        "How do you handle state management in both frontend and backend?",
        "Describe your experience with both SQL and NoSQL databases.",
        "How do you secure a full-stack application?",
        "What is WebSocket and when would you use it?",
        "Explain how you would deploy a full-stack application to the cloud.",
        "How do you handle error handling and logging across the stack?",
        "Describe your approach to testing in a full-stack application.",
    ],
    "Python Developer": [
        "Explain the difference between list, tuple, and set in Python.",
        "What is the difference between deep copy and shallow copy?",
        "Describe the Python GIL (Global Interpreter Lock).",
        "What are decorators and how do you use them?",
        "Explain the difference between synchronous and asynchronous programming in Python.",
        "What is a context manager and how do you create one?",
        "How do you handle exceptions in Python?",
        "What is the difference between range() and xrange()?",
    ],
}

# Job requirements by role
JOB_REQUIREMENTS = {
    "Backend": "Python, SQL, API design, scalable systems, Docker, Kubernetes.",
    "Frontend": "React, CSS, Accessibility, State management, TypeScript.",
    "Data Scientist": "Python, Pandas, Scikit-Learn, SQL, Statistics, Machine Learning.",
    "DevOps": "Docker, Kubernetes, CI/CD, AWS/Azure/GCP, Terraform, Prometheus.",
    "Full Stack": "JavaScript/TypeScript, React, Node.js, Python, SQL, Cloud services.",
    "Python Developer": "Python, Django/Flask, SQL, Git, REST APIs, Testing.",
}

# Model configuration
MODEL_CONFIG = {
    "model": "gemini-2.5-flash",
    "temperature": 0.7,
}

# Application settings
APP_CONFIG = {
    "max_name_length": 50,
    "default_name": "Guest",
    "default_role": "Backend",
}
