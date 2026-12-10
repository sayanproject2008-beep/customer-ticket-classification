
const ticketForm = document.getElementById("ticketForm");

const subjectInput = document.getElementById("subject");
const bodyInput = document.getElementById("body");

const submitBtn = document.getElementById("submitBtn");
const loading = document.getElementById("loading");
const result = document.getElementById("result");
const error = document.getElementById("error");

const queueElement = document.getElementById("queue");
const confidenceElement = document.getElementById("confidence");


ticketForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    const subject = subjectInput.value.trim();
    const body = bodyInput.value.trim();

    // Validate input
    if (!subject || !body) {
        error.textContent = "Please enter both subject and description.";
        error.classList.remove("hidden");
        result.classList.add("hidden");
        return;
    }

    // Show loading
    loading.classList.remove("hidden");
    result.classList.add("hidden");
    error.classList.add("hidden");

    submitBtn.disabled = true;
    submitBtn.textContent = "Classifying...";

    try {

        const response = await fetch("/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                subject: subject,
                body: body
            })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Classification failed.");
        }

        // Display prediction
        queueElement.textContent = data.predicted_queue;

        confidenceElement.textContent =
            data.confidence_percentage + "%";

        result.classList.remove("hidden");

    } catch (err) {

        error.textContent =
            err.message || "Something went wrong. Please try again.";

        error.classList.remove("hidden");

    } finally {

        loading.classList.add("hidden");

        submitBtn.disabled = false;
        submitBtn.textContent = "Classify Ticket";

    }

});
