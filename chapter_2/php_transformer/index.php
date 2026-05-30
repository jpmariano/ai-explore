<?php

$token = getenv("HF_TOKEN");

$url = "https://router.huggingface.co/hf-inference/models/openai-community/gpt2";

$data = [
    "inputs" => "Artificial intelligence is",
    "parameters" => [
        "max_new_tokens" => 30
    ]
];

$ch = curl_init($url);

curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
curl_setopt($ch, CURLOPT_POST, true);
curl_setopt($ch, CURLOPT_HTTPHEADER, [
    "Authorization: Bearer " . $token,
    "Content-Type: application/json"
]);
curl_setopt($ch, CURLOPT_POSTFIELDS, json_encode($data));

$response = curl_exec($ch);
curl_close($ch);

echo $response;