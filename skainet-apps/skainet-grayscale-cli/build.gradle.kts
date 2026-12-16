plugins {
    alias(libs.plugins.jetbrainsKotlinJvm)
    application
}

dependencies {
    implementation(project(":skainet-lang:skainet-lang-core"))
    implementation(project(":skainet-backends:skainet-backend-cpu"))
    implementation(project(":skainet-io:skainet-io-image"))
    implementation(project(":skainet-lang:skainet-lang-models"))
    testImplementation(kotlin("test"))
}

application {
    mainClass.set("sk.ainet.apps.grayscale.GrayscaleImageCliKt")
}
