document.addEventListener("DOMContentLoaded", function () {

    // ---------------------------------------------------------
    // Burger sidebar
    // ---------------------------------------------------------
    const burgerBtn = document.getElementById("burgerBtn");
    const sidebar = document.getElementById("sidebar");
    const sidebarOverlay = document.getElementById("sidebarOverlay");

    function openSidebar() {
        if (sidebar) sidebar.classList.add("open");
        if (sidebarOverlay) sidebarOverlay.classList.add("show");
        document.body.classList.add("menu-open");
    }

    function closeSidebar() {
        if (sidebar) sidebar.classList.remove("open");
        if (sidebarOverlay) sidebarOverlay.classList.remove("show");
        document.body.classList.remove("menu-open");
    }

    if (burgerBtn) {
        burgerBtn.addEventListener("click", function (event) {
            event.stopPropagation();

            if (sidebar && sidebar.classList.contains("open")) {
                closeSidebar();
            } else {
                openSidebar();
            }
        });
    }

    if (sidebarOverlay) {
        sidebarOverlay.addEventListener("click", closeSidebar);
    }

    // ---------------------------------------------------------
    // Settings dropdown
    // This is intentionally separate from the user profile dropdown.
    // ---------------------------------------------------------
    const settingsToggle = document.getElementById("settingsToggle");
    const settingsMenu = document.getElementById("settingsMenu");
    const settingsArrow = document.getElementById("settingsArrow");

    if (settingsToggle && settingsMenu) {
        settingsToggle.addEventListener("click", function (event) {
            event.preventDefault();
            event.stopPropagation();

            settingsMenu.classList.toggle("show");

            if (settingsArrow) {
                settingsArrow.textContent =
                    settingsMenu.classList.contains("show") ? "▴" : "▾";
            }
        });
    }

    // ---------------------------------------------------------
    // User dropdown
    // ---------------------------------------------------------
    const userBtn = document.getElementById("userBtn");
    const userDropdown = document.getElementById("userDropdown");

    if (userBtn && userDropdown) {
        userBtn.addEventListener("click", function (event) {
            event.stopPropagation();
            userDropdown.classList.toggle("show");
        });
    }

    document.addEventListener("click", function (event) {
        if (
            userDropdown &&
            !userDropdown.contains(event.target) &&
            userBtn &&
            !userBtn.contains(event.target)
        ) {
            userDropdown.classList.remove("show");
        }

        if (
            settingsMenu &&
            !settingsMenu.contains(event.target) &&
            settingsToggle &&
            !settingsToggle.contains(event.target)
        ) {
            settingsMenu.classList.remove("show");

            if (settingsArrow) {
                settingsArrow.textContent = "▾";
            }
        }
    });

    // ---------------------------------------------------------
    // Close mobile sidebar after navigation
    // ---------------------------------------------------------
    document.querySelectorAll(".sidebar a").forEach(function (link) {
        link.addEventListener("click", function () {
            if (window.innerWidth <= 900) {
                closeSidebar();
            }
        });
    });

    // ---------------------------------------------------------
    // File upload display
    // ---------------------------------------------------------
    const datasetFile = document.getElementById("datasetFile");
    const selectedFile = document.getElementById("selectedFile");

    if (datasetFile && selectedFile) {
        datasetFile.addEventListener("change", function () {
            if (datasetFile.files.length > 0) {
                selectedFile.textContent =
                    "Selected: " + datasetFile.files[0].name;
            } else {
                selectedFile.textContent = "No file selected";
            }
        });
    }

    // ---------------------------------------------------------
    // Upload page: CSV / Image mode toggle
    //
    // Swapping the file input's `accept` attribute to a clean wildcard
    // ("image/*") when Image mode is selected is what makes the native
    // file picker reliably show image files — a mixed list like
    // ".csv,.png,.jpg" can cause some browsers/OS dialogs to hide files
    // that don't match the first pattern.
    // ---------------------------------------------------------
    const modeCsvBtn = document.getElementById("modeCsvBtn");
    const modeImageBtn = document.getElementById("modeImageBtn");
    const uploadHeading = document.getElementById("uploadHeading");
    const uploadHelpText = document.getElementById("uploadHelpText");
    const uploadIcon = document.getElementById("uploadIcon");
    const csvNote = document.getElementById("csvNote");
    const imageNote = document.getElementById("imageNote");

    if (modeCsvBtn && modeImageBtn && datasetFile) {
        const setUploadMode = function (mode) {
            const isImage = mode === "image";

            modeCsvBtn.classList.toggle("active", !isImage);
            modeImageBtn.classList.toggle("active", isImage);

            datasetFile.setAttribute("accept", isImage ? "image/*" : ".csv,text/csv");
            datasetFile.value = "";
            if (selectedFile) {
                selectedFile.textContent = "No file selected";
            }

            if (uploadHeading) {
                uploadHeading.textContent = isImage ? "Choose Image File" : "Choose CSV File";
            }
            if (uploadIcon) {
                uploadIcon.textContent = isImage ? "🖼️" : "📁";
            }
            if (uploadHelpText) {
                uploadHelpText.innerHTML = isImage
                    ? "Upload a clear photo or screenshot that shows <strong>temperature</strong> and/or " +
                      "<strong>humidity</strong> (e.g. a weather app screen). The app runs OCR (text " +
                      "recognition) to read those values automatically."
                    : "Required columns: <strong>rainfall, river_level, vibration, temperature, humidity</strong>. " +
                      "A <strong>disaster</strong> column may also be present as the original label, but it is " +
                      "not used as an input during prediction.";
            }

            if (csvNote) csvNote.style.display = isImage ? "none" : "block";
            if (imageNote) imageNote.style.display = isImage ? "block" : "none";
        };

        modeCsvBtn.addEventListener("click", function () { setUploadMode("csv"); });
        modeImageBtn.addEventListener("click", function () { setUploadMode("image"); });
    }

    // ---------------------------------------------------------
    // Prediction form loading state
    // ---------------------------------------------------------
    const predictionForm = document.getElementById("predictionForm");

    if (predictionForm) {
        predictionForm.addEventListener("submit", function () {
            const button = predictionForm.querySelector("button[type='submit']");
            if (button) {
                button.disabled = true;
                button.textContent = "⏳ Predicting...";
            }
        });
    }

    const uploadForm = document.getElementById("uploadForm");

    if (uploadForm) {
        uploadForm.addEventListener("submit", function () {
            const button = uploadForm.querySelector("button[type='submit']");
            if (button) {
                button.disabled = true;
                button.textContent = "⏳ Processing Dataset...";
            }
        });
    }

    // ---------------------------------------------------------
    // Graphs
    // ---------------------------------------------------------
    if (
        typeof Chart !== "undefined" &&
        window.dashboardChartData
    ) {
        const data = window.dashboardChartData;

        const sensorCanvas = document.getElementById("sensorChart");
        const riskCanvas = document.getElementById("riskChart");

        if (data.type === "single") {
            // Bar chart for the five current sensor readings.
            if (sensorCanvas) {
                new Chart(sensorCanvas, {
                    type: "bar",
                    data: {
                        labels: [
                            "Rainfall",
                            "River Level",
                            "Vibration",
                            "Temperature",
                            "Humidity"
                        ],
                        datasets: [{
                            label: "Current Sensor Value",
                            data: data.values
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: {
                                display: true
                            }
                        },
                        scales: {
                            y: {
                                beginAtZero: true
                            }
                        }
                    }
                });
            }

            // Doughnut chart showing the ML result.
            if (riskCanvas) {
                const isDanger = Number(data.predictions[0]) === 1;

                new Chart(riskCanvas, {
                    type: "doughnut",
                    data: {
                        labels: ["Safe", "Disaster"],
                        datasets: [{
                            data: isDanger ? [0, 1] : [1, 0]
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: {
                                position: "bottom"
                            }
                        }
                    }
                });
            }
        }

        if (data.type === "batch") {
            // For large files, the backend predicts ALL rows but the chart
            // displays the first 50 rows so the graph remains readable.
            if (sensorCanvas) {
                new Chart(sensorCanvas, {
                    type: "line",
                    data: {
                        labels: data.labels.map(function (x) {
                            return "Row " + x;
                        }),
                        datasets: [
                            {
                                label: "Rainfall",
                                data: data.rainfall,
                                tension: 0.2
                            },
                            {
                                label: "River Level",
                                data: data.river_level,
                                tension: 0.2
                            },
                            {
                                label: "Vibration",
                                data: data.vibration,
                                tension: 0.2
                            },
                            {
                                label: "Temperature",
                                data: data.temperature,
                                tension: 0.2
                            },
                            {
                                label: "Humidity",
                                data: data.humidity,
                                tension: 0.2
                            }
                        ]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {
                            mode: "index",
                            intersect: false
                        },
                        scales: {
                            y: {
                                beginAtZero: true
                            }
                        }
                    }
                });
            }

            if (riskCanvas) {
                new Chart(riskCanvas, {
                    type: "line",
                    data: {
                        labels: data.labels.map(function (x) {
                            return "Row " + x;
                        }),
                        datasets: [{
                            label: "Predicted Risk (0 = Safe, 1 = Disaster)",
                            data: data.predictions,
                            stepped: true,
                            tension: 0
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: {
                                min: 0,
                                max: 1,
                                ticks: {
                                    stepSize: 1,
                                    callback: function (value) {
                                        return value === 1 ? "Disaster" : "Safe";
                                    }
                                }
                            }
                        }
                    }
                });
            }
        }
    }
});
