# Assumptions

For the purpose of this prototype and AI Cashless Pre-Authorisation Copilot, the following assumptions apply regarding the uploaded images and documents:

1. **Document Availability:** We assume that all required prescription images, lab reports, consultation notes, and other medical documents being uploaded are currently present, fully accessible, and relevant to the case.
2. **Real-World Scaling:** For scaling the application into a real-world production environment, the document validation logic, OCR parsing, and rules evaluation will be adapted and scaled accordingly to handle missing data, diverse image qualities, and real-world hospital data structures.
3. **Rule Set:** The rules defined in `rules.json` are standard TPA checking guidelines. In a real-world scenario, these rules will be dynamically mapped to specific insurance policies and TPA criteria.
